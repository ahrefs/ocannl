open Base
open Ir
module Tn = Tnode
module Lazy = Utils.Lazy
module H = Hip
open Backend_intf

type timing_phase_probe = {
  workgroups : int;
  kernel : H.Module.func;
  host_ids : Unsigned.uint32 Ctypes.ptr;
  device_address : Unsigned.size_t;
  release_host_ids : unit -> unit;
  mutable reported_unrecognized_phase : bool;
}

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_HIP_BACKEND=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_HIP_BACKEND"]

let () =
  H.hip_call_hook :=
    Some
      (fun ~message:_message ~status:_status ->
        [%debug_sexp
          [%log5_block
            _message;
            if not @@ H.is_success _status then [%log (_status : H.result)]]])

module Backend_buffer = struct
  type buffer_ptr = H.Deviceptr.t

  let sexp_of_buffer_ptr ptr = Sexp.Atom (H.Deviceptr.string_of ptr)
end

module Device_config = struct
  include Backend_buffer

  type dev = {
    dev : H.Device.t;
    primary_context : H.Context.t;
    timing_phase_probe : ((timing_phase_probe, string) Result.t option Lazy.t[@sexp.opaque]);
    timing_phase_lock : (Stdlib.Mutex.t[@sexp.opaque]);
    graph_execs : (H.Graph.exec Backend_impl.Weak_registry.t[@sexp.opaque]);
  }
  [@@deriving sexp_of]

  type runner = H.Stream.t [@@deriving sexp_of]
  type event = { device_id : int; raw : H.Delimited_event.t } [@@deriving sexp_of]

  let name = "hip"
end

module Device_stream = Backend_impl.Device_types_ll (Device_config)
open Device_config

let set_ctx ctx = H.Context.set_current ctx

(* The HIP slab allocator: a private [(device_id, pool_id) -> hipDeviceptr_t] table backing the
   shared {!Backend_intf.Slab_alloc}. *)
module Slab = struct
  open Backend_intf

  type device = Device_stream.device
  type buffer_ptr = H.Deviceptr.t

  (* Requested sizes are tracked alongside the pointers so [get_used_memory] can report the bytes
     OCANNL allocated on the device (gh-ocannl-289, mirroring the CUDA backend): the driver's
     [get_free_and_total_mem] moves in allocation granules, which hides sub-granule effects such as
     the liveness planner's arena savings (gh-ocannl-489) and counts other processes' memory. On an
     APU sharing memory with the display that second effect dominates outright — it is what made
     test/operations/buffer_aliasing report the planner INCREASING the training footprint here while
     decreasing it everywhere else (gh-ocannl-542). *)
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
      H.Deviceptr.mem_free ptr;
      Resource_fault_injection.hit ~artifact Gpu_slab_freed
    with exn ->
      let bt = Stdlib.Printexc.get_raw_backtrace () in
      if not (H.Deviceptr.is_freed ptr) then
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
      try H.Deviceptr.mem_alloc ~size_in_bytes
      with
      | H.Hip_error { status; message }
      when match H.sexp_of_result status with
           | Sexp.Atom "HIP_ERROR_OUT_OF_MEMORY" -> true
           | _ -> false
      ->
        (* gh-ocannl-1326: typed here, where the refused size is known, so that every allocation
           site reports one backend-independent shape ([Schedule_outcome.protect] classifies it). *)
        let free =
          try Some (fst (H.Device.get_free_and_total_mem ())) with H.Hip_error _ -> None
        in
        raise
          (Schedule_outcome.Device_memory_exhausted
             {
               backend = name;
               requested = size_in_bytes;
               free;
               detail = "HIP_ERROR_OUT_OF_MEMORY raised by " ^ message;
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
       via the hipjit ?offset / ?dst_offset / ?src_offset params or via H.Deviceptr.offset. *)
    with_pools (fun () -> fst (Hashtbl.find_exn pools (device.device_id, pool_id)))

  let used_memory (device : device) =
    with_pools (fun () ->
        Hashtbl.fold pools ~init:0 ~f:(fun ~key:(dev_id, _) ~data:(_, size) acc ->
            if dev_id = device.device_id then acc + size else acc))

  let zero_ranges (device : device) ranges =
    List.iter ranges ~f:(fun (loc, size_in_bytes) ->
        let base = resolve_pool device loc in
        if size_in_bytes > 0 then
          H.Stream.memset_d8 ~offset:loc.offset base Unsigned.UChar.zero ~length:size_in_bytes
            device.runner)
end

(* The HIP SDK include dir (no-spaces junction on Windows / HIP_PATH / /opt/rocm / /usr),
   forward-slashed for the clang command line. [None] when no SDK is found (the Linux
   built-in-headers path). [/usr] is the distro ROCm stack (Ubuntu 26.04's packages, the native
   fleet's AMD boxes), which has no /opt/rocm and is only reached through [HIP_PATH=/usr] from a
   login shell: without it a bare non-login environment -- tools/machine-verify.sh's hermetic leg --
   found no rocWMMA headers either, since [rocwmma_include_dir] searches this tree, and every WMMA
   test silently ran the scalar fallback while staying green (gh-ocannl-1070). It comes last so an
   explicit [HIP_PATH] or a vendor /opt/rocm install is the tree this module probes and names.
   Lifted out of [Impl] for the same reason [Cuda_backend.cuda_include_options] was: it is a policy
   every hiprtc caller has to agree with, and tools/fp8_soak.ml is one -- a soak that guessed its
   own include path would report the HIP arm ready and then fail to compile its kernel wherever the
   SDK does not sit where the guess looked (Codex P2 on PR #463, for the CUDA side of the same
   program).

   Naming a tree with [-I] does not make hiprtc read it first (gh-ocannl-2806). comgr puts [-isystem
   R/include -isystem H/include] ahead of every caller option. R is [ROCM_PATH] when it is
   non-empty, else comgr's own ROCm root ([/usr] on the distro ROCm 7.1 stack). H is [HIP_PATH]
   whenever it is set, even to the empty string (giving [/include]), else [R/hip]. comgr reads
   [ROCM_PATH] once, at a process's first compile. clang drops a caller [-I] that names a directory
   already among the system ones, so with [HIP_PATH] set, this [-I] is a no-op and the [HIP_PATH]
   tree is searched after [R/include]. A planted [#error] in its [rocwmma.hpp] did not fire, and
   [/usr/include]'s copy was compiled. No caller option can move a directory comgr already lists
   ahead of [R/include]. Its environment can: [ROCM_PATH] set to the [HIP_PATH] tree before that
   first compile makes both system directories that tree. That is the user's remedy, and the backend
   does not apply it itself, because it leaves the environment as it found it. A tree outside R and
   H, such as a [ROCWMMA_PATH] clone, keeps its [-I] and is read first. hiprtc's dependency list
   names what it read, so the timing identity ([observed_headers]) stays truthful either way. *)
(* gh-ocannl-1026: a once-computed value any domain may ask for first. Two domains forcing one OCaml
   [lazy] at once raise [Lazy.Undefined], and a timing-identity lookup, a compile and a capability
   query can each be the first to ask for an include directory. *)
let synchronized_once compute =
  let lock = Stdlib.Mutex.create () and value = ref None in
  fun () ->
    Stdlib.Mutex.protect lock (fun () ->
        match !value with
        | Some v -> v
        | None ->
            let v = compute () in
            value := Some v;
            v)

let nonempty = function Some "" | None -> None | Some v -> Some v
let forward_slashes s = String.map s ~f:(fun c -> if Char.(c = '\\') then '/' else c)

let strip_trailing_slashes p =
  let p = forward_slashes p in
  let rec loop len = if len > 1 && Char.equal p.[len - 1] '/' then loop (len - 1) else len in
  let len = loop (String.length p) in
  if len = String.length p then p else String.sub p ~pos:0 ~len

let join_subdir base sub =
  let base = strip_trailing_slashes base in
  if String.equal base "/" then "/" ^ sub else base ^ "/" ^ sub

let default_rocm_roots = [ "/opt/rocm"; "/usr" ]

(* The SDK root the backend resolves, given [LOCALAPPDATA] and [HIP_PATH]: [hip_sdk_include_dir]'s
   lookup, and with [hip_path:None] the root it falls back to, which [warn_if_hip_path_shadowed]
   compares against. *)
let hip_sdk_root_of ~localappdata ~hip_path ~file_exists =
  let candidates =
    (match nonempty localappdata with Some l -> [ join_subdir l "hip_path_link" ] | None -> [])
    @ (match hip_path with Some p -> [ strip_trailing_slashes p ] | None -> [])
    @ default_rocm_roots
  in
  List.find candidates ~f:(fun p -> file_exists (join_subdir p "include/hip/hip_fp16.h"))

let hip_sdk_root ~hip_path =
  hip_sdk_root_of ~localappdata:(Sys.getenv "LOCALAPPDATA") ~hip_path
    ~file_exists:Stdlib.Sys.file_exists

let hip_sdk_include_dir =
  synchronized_once (fun () ->
      Option.map
        (hip_sdk_root ~hip_path:(Sys.getenv "HIP_PATH"))
        ~f:(fun p -> join_subdir p "include"))

let hip_include_options () = match hip_sdk_include_dir () with Some d -> [ "-I" ^ d ] | None -> []

(* gh-ocannl-2806: with [HIP_PATH] naming a tree while [ROCM_PATH] is unset or empty, comgr's own
   ROCm root may be another tree, and hiprtc then reads that root's headers first (above). Which
   root comgr uses is not knowable from here, so the warning rests on the environment and is worded
   as a possibility. A [HIP_PATH] naming the root the backend resolves without it (the
   [LOCALAPPDATA] junction, /opt/rocm or /usr) names the default install -- the fleet's login shells
   set [HIP_PATH=/usr] to reach the distro tree (gh-ocannl-1070) -- and stays silent. A pure
   function of the two variables, that root and a flag the warning itself sets, so a silent compile
   leaves the warning to the first compile whose environment qualifies, and the predicate and the
   once-only firing are tested without an SDK; the caller passes [HIP_PATH] and the root as
   realpaths. *)
let hip_path_shadowed_tag = "hip: HIP_PATH's headers may not be the ones hiprtc reads first:"

let hip_path_warning_once ~checked ~hip_path ~rocm_path ~default_root =
  match (nonempty hip_path, nonempty rocm_path) with
  | Some hip_path, None
    when (not (Option.equal String.equal (Some hip_path) default_root))
         && Atomic.compare_and_set checked false true ->
      Some
        (Printf.sprintf
           "%s HIP_PATH=%s is set and ROCM_PATH is unset or empty. hiprtc's comgr puts its own \
            ROCm root's include directory ahead of HIP_PATH's as system includes, and clang drops \
            an -I naming either; set ROCM_PATH to the same tree as HIP_PATH if you mean HIP_PATH's \
            headers to win (gh-ocannl-2806)."
           hip_path_shadowed_tag hip_path)
  | _ -> None

let hip_path_warned = Atomic.make false
let hip_path_real path = try Unix.realpath path with Unix.Unix_error _ -> path

let default_sdk_root =
  synchronized_once (fun () -> Option.map (hip_sdk_root ~hip_path:None) ~f:hip_path_real)

let warn_if_hip_path_shadowed () =
  if not (Atomic.get hip_path_warned) then
    Option.iter
      (hip_path_warning_once ~checked:hip_path_warned
         ~hip_path:(Option.map (Sys.getenv "HIP_PATH") ~f:hip_path_real)
         ~rocm_path:(Sys.getenv "ROCM_PATH") ~default_root:(default_sdk_root ()))
      ~f:(Stdio.eprintf "%s\n%!")

(* The two guarded narrowing helpers HIP emits in place of a bare cast (gh-ocannl-647), as SOURCE
   TEXT, so a caller sweeping them sweeps the shipped definitions rather than a transcription of
   them -- tools/fp8_soak.ml's HIP arm, whose whole subject is what the guard does and does not
   change. Raises rather than silently returning less if either helper is renamed: a soak that
   quietly stopped sweeping the guard would keep printing the same passing line. *)
let fp8_guard_helper_names = [ "ocannl_single_to_fp8_uniform"; "ocannl_double_to_fp8_uniform" ]

let fp8_guard_source () =
  List.map fp8_guard_helper_names ~f:(fun wanted ->
      match List.find Builtins_hip.builtins ~f:(fun (name, _, _) -> String.equal name wanted) with
      | Some (_, code, _) -> code
      | None ->
          raise
          @@ Utils.User_error
               ("Hip_backend.fp8_guard_source: no builtin named " ^ wanted
              ^ " -- Builtins_hip and this list have drifted apart"))
  |> String.concat ~sep:"\n"

(* The directory supplying a COMPLETE rocWMMA header tree under hiprtc/comgr's actual include search
   order, or [None] when the winning tree is absent, incomplete, or cannot be determined
   (gh-ocannl-2866). rocWMMA is header-only and is NOT in the ROCm Windows SDK, hence the
   [ROCWMMA_PATH] and [%LOCALAPPDATA%/rocwmma] search paths alongside the SDK tree.

   "Complete" is load-bearing, not pedantry (gh-ocannl-1032): Ubuntu 26.04's librocwmma-dev 7.1.0
   installs the five umbrella headers into /usr/include/rocwmma WITHOUT the rocwmma/internal/
   directory that rocwmma.hpp's very first include needs, and that is the tree an [apt install
   rocwmma] leaves behind on the distro ROCm stack. Probing rocwmma.hpp alone accepts it, and then
   every tensorized kernel fails at hiprtc with "'internal/accessors.hpp' file not found" -- turning
   a clean capability decline into a compile error on the one path that is supposed to be
   unreachable when the headers are absent. So require an internal header too; [types.hpp] is one
   rocwmma.hpp pulls in unconditionally.

   Completeness must be checked on the tree that WINS the include lookup, never used to skip an
   incomplete winner (gh-ocannl-2866): comgr puts [-isystem R/include -isystem H/include] ahead of
   caller options (gh-ocannl-2806), and clang appends [/usr/include] as a standard system directory
   on Linux, dropping any caller [-I] that duplicates a system directory while keeping non-system
   [-I] directories ahead of them in option order ([hip_include_options] then
   [rocwmma_include_options]). - R is [ROCM_PATH] when non-empty; otherwise comgr's own built-in
   root, which cannot be read from here (gh-ocannl-2806), so every default root present on disk
   ([/opt/rocm], [/usr]) is a possible R. - H is [HIP_PATH] whenever set (even empty, giving
   [/include]), else [R/hip].

   MMA is advertised only when every possible R resolves to the same winning tree and that tree is
   complete; otherwise this declines with [None]. *)
let has_rocwmma_header ~file_exists dir = file_exists (join_subdir dir "rocwmma/rocwmma.hpp")

let is_complete_rocwmma ~file_exists dir =
  has_rocwmma_header ~file_exists dir && file_exists (join_subdir dir "rocwmma/internal/types.hpp")

(* comgr reads [ROCM_PATH] and [HIP_PATH] once, at the process's first hiprtc compile
   (gh-ocannl-2806, gh-ocannl-2866). Record the values seen right before the first compile enters
   hiprtc so a subsequent in-process env switch cannot make [resolve_rocwmma_include_dir] advertise
   a tree that comgr will not search. *)
type latched_comgr_env = { rocm_path : string option; hip_path : string option }

let latched_comgr_env : latched_comgr_env option Stdlib.Atomic.t = Stdlib.Atomic.make None

let record_comgr_env_once () =
  if Option.is_none (Stdlib.Atomic.get latched_comgr_env) then
    let current = { rocm_path = Sys.getenv "ROCM_PATH"; hip_path = Sys.getenv "HIP_PATH" } in
    ignore (Stdlib.Atomic.compare_and_set latched_comgr_env None (Some current) : bool)

let resolve_rocwmma_include_dir ?(realpath = Fn.id) ?hip_sdk_include_dir ?latched_rocm_path
    ?latched_hip_path ~rocwmma_path ~localappdata ~rocm_path ~hip_path ~file_exists () =
  let canonical dir = strip_trailing_slashes (realpath (strip_trailing_slashes dir)) in
  let same_dir a b = String.equal (canonical a) (canonical b) in
  let mem_dir dirs d = List.exists dirs ~f:(same_dir d) in
  let hip_sdk_inc =
    match hip_sdk_include_dir with
    | Some cached -> Option.map cached ~f:strip_trailing_slashes
    | None ->
        Option.map (hip_sdk_root_of ~localappdata ~hip_path ~file_exists) ~f:(fun p ->
            join_subdir p "include")
  in
  let explicit_extra_dir =
    let candidates =
      (match nonempty rocwmma_path with
        | Some p ->
            let p = strip_trailing_slashes p in
            [ p; join_subdir p "include"; join_subdir p "library/include" ]
        | None -> [])
      @
      match nonempty localappdata with
      | Some l -> [ join_subdir l "rocwmma/library/include" ]
      | None -> []
    in
    List.find candidates ~f:(has_rocwmma_header ~file_exists)
  in
  let possible_rocm_roots ~hip_path rocm_path =
    match nonempty rocm_path with
    | Some r -> [ strip_trailing_slashes r ]
    | None ->
        let present =
          List.filter default_rocm_roots ~f:(fun r ->
              (* A runtime-only ROCm install can supply comgr without development headers, so the
                 root's own existence keeps it in play alongside header-bearing roots. *)
              file_exists r
              || file_exists (join_subdir r "include/hip/hip_fp16.h")
              || has_rocwmma_header ~file_exists (join_subdir r "include")
              || Option.is_none hip_path
                 && has_rocwmma_header ~file_exists (join_subdir r "hip/include"))
        in
        if List.is_empty present then default_rocm_roots else present
  in
  let system_dirs_for ~hip_path r =
    let r_inc = join_subdir r "include" in
    let h_inc =
      match hip_path with Some h -> join_subdir h "include" | None -> join_subdir r "hip/include"
    in
    [ r_inc; h_inc; "/usr/include" ]
  in
  let winner_for ~hip_path r =
    let sys = system_dirs_for ~hip_path r in
    let kept_user_i =
      List.filter_opt [ hip_sdk_inc; explicit_extra_dir ]
      |> List.filter ~f:(fun d -> not (mem_dir sys d))
    in
    List.find (kept_user_i @ sys) ~f:(has_rocwmma_header ~file_exists)
  in
  let rocm_values =
    match latched_rocm_path with
    | None -> [ rocm_path ]
    | Some latched ->
        if Option.equal String.equal (nonempty latched) (nonempty rocm_path) then [ rocm_path ]
        else [ latched; rocm_path ]
  in
  let hip_values =
    match latched_hip_path with
    | None -> [ hip_path ]
    | Some latched ->
        if Option.equal String.equal latched hip_path then [ hip_path ] else [ latched; hip_path ]
  in
  let scenarios =
    List.concat_map hip_values ~f:(fun hip_v ->
        List.concat_map rocm_values ~f:(fun rocm_v ->
            List.map (possible_rocm_roots ~hip_path:hip_v rocm_v) ~f:(fun r -> (r, hip_v))))
  in
  match List.map scenarios ~f:(fun (r, hip_v) -> winner_for ~hip_path:hip_v r) with
  | Some first :: rest
    when List.for_all rest ~f:(function Some d -> same_dir first d | None -> false)
         && is_complete_rocwmma ~file_exists first ->
      (* Keep [hip_sdk_inc]'s spelling (such as the no-spaces Windows junction) when the winning
         directory resolves to the same tree. *)
      Some
        (match hip_sdk_inc with Some sdk_inc when same_dir sdk_inc first -> sdk_inc | _ -> first)
  | _ -> None

(* Computed against the cached [hip_sdk_include_dir] and the first-compile latched comgr environment
   (if any) so in-process env switches cannot leave [mma_supported], [-I] options, [hardware_limits]
   and [host_capabilities] disagreeing with what hiprtc will read. Deliberately does not inspect
   [hip_extra_compile_options] (gh-ocannl-2866 scope decision). *)
let rocwmma_include_dir () =
  let latched = Stdlib.Atomic.get latched_comgr_env in
  resolve_rocwmma_include_dir ~realpath:hip_path_real ~hip_sdk_include_dir:(hip_sdk_include_dir ())
    ?latched_rocm_path:(Option.map latched ~f:(fun e -> e.rocm_path))
    ?latched_hip_path:(Option.map latched ~f:(fun e -> e.hip_path))
    ~rocwmma_path:(Sys.getenv "ROCWMMA_PATH") ~localappdata:(Sys.getenv "LOCALAPPDATA")
    ~rocm_path:(Sys.getenv "ROCM_PATH") ~hip_path:(Sys.getenv "HIP_PATH")
    ~file_exists:Stdlib.Sys.file_exists ()

let rocwmma_include_options () =
  Option.to_list (Option.map (rocwmma_include_dir ()) ~f:(fun d -> "-I" ^ d))

let hip_probe_include_options () =
  List.stable_dedup (hip_include_options () @ rocwmma_include_options ()) ~compare:String.compare

(* The header trees, compiler version and loaded module identity can move independently. All are
   available before backend initialization. *)
let host_capabilities () =
  [
    (* The headers fingerprinted are the ones kernels include, read off the text that includes them,
       so a header added to the prelude is tracked without a second list to keep in step. *)
    ( "hip_include",
      Utils.capability_dir
        ~requires:(Cuda_like_config.Hip.prelude_headers ())
        (hip_sdk_include_dir ()) );
    ( "rocwmma_include",
      Utils.capability_dir
        ~requires:
          (Cuda_like_config.Hip.conditional_headers ()
          (* The completeness half of [rocwmma_include_dir]'s own probe. *)
          @ [ "rocwmma/internal/types.hpp" ])
        (rocwmma_include_dir ()) );
    ( "hiprtc",
      try
        Resource_fault_injection.hit
          ~artifact:
            (Resource_fault_injection.Host_probe { backend = name; probe = "hiprtc_version" })
          Hip_host_capabilities_before_hiprtc_version;
        let major, minor = Hiprtc.version () in
        Printf.sprintf "%d.%d" major minor
      with
      (* [Failure]: hipjit's loader refuses a hiprtc library that does not export the symbol. *)
      | Hiprtc.Hiprtc_error _ | Hiprtc.Library_not_found _ | Failure _ ->
        "unavailable" );
  ]
  (* A patched module can keep its release version while its source checksum changes. *)
  @ List.filter_map
      [
        ("amdgpu_module_version", "/sys/module/amdgpu/version");
        ("amdgpu_module_srcversion", "/sys/module/amdgpu/srcversion");
      ]
      ~f:(fun (key, path) -> Option.map (Utils.capability_file path) ~f:(fun value -> (key, value)))

module Impl : sig
  include Ir.Backend_impl.Lowered_backend

  val hip_to_code : name:string -> string -> Hiprtc.compile_to_code_result
  val routine_name_probe : with_rocwmma:bool -> unit -> Ir.C_syntax.routine_name_probe
  val init_for_inline_tests : unit -> unit
  val allocate_mapped_phase_memory_for_test : int -> unit -> unit
end = struct
  include Backend_impl.Device (Device_stream) (Slab)

  (* The concrete [buffer_ptr]/[buffer] + sexps for the impl-facing interface (no longer carried by
     the shared [Device_config_common]). *)
  include Backend_buffer

  let ctx_of (context : context) = context.device.dev.primary_context
  let event_device_id event = Some event.device_id
  let is_done event = H.Delimited_event.query event.raw
  let will_wait_for context event = H.Delimited_event.wait context.device.runner event.raw
  let sync event = H.Delimited_event.synchronize event.raw
  let events_recorded = Atomic.make 0

  let all_work (device : device) =
    Atomic.incr events_recorded;
    { device_id = device.device_id; raw = H.Delimited_event.record device.runner }

  (* The inline-test harness ([ppx_inline_test]'s runner, which hosts ppx_expect tests) is detected
     by its command line, the same way [Ppx_inline_test_lib] switches to test mode. *)
  let am_running_inline_tests =
    Array.length Stdlib.Sys.argv > 1 && String.equal Stdlib.Sys.argv.(1) "inline-test-runner"

  (* On Windows, amdhip64_N.dll prints a "HIP Library Path: <dll>" banner to stdout when the runtime
     first initializes (rocclr os_win32.cpp; unconditional — not gated by AMD_LOG_LEVEL), which
     would pollute expect-test and .expected-test outputs. Silence OS-level stdout (fd 1) across the
     first HIP call; the redirect is harmless on platforms without the banner. Inside a ppx_expect
     capture the descriptor games corrupt the harness's bookkeeping (removing its capture file fails
     with a sharing violation), so skip there — the inline-test case is instead handled by the eager
     module-init forcing below, which runs before any capture starts. *)
  let quiet_first_call f =
    if am_running_inline_tests then f ()
    else (
      Stdlib.flush Stdlib.stdout;
      let original = Unix.dup Unix.stdout in
      let devnull =
        Unix.openfile (if Stdlib.Sys.win32 then "NUL" else "/dev/null") [ Unix.O_WRONLY ] 0o666
      in
      Unix.dup2 devnull Unix.stdout;
      Exn.protect ~f ~finally:(fun () ->
          Stdlib.flush Stdlib.stdout;
          Unix.dup2 original Unix.stdout;
          Unix.close original;
          Unix.close devnull))

  (* Driver initialization and device discovery are lazy: the singleton [Impl] module initializes at
     program startup (Backends instantiates it eagerly for nameable types), and hipjit is a depopt
     -- the library being installed does not imply a usable driver/GPU. Forcing here, at first
     device use, keeps CPU-only runs from touching the driver and lets [Context.auto] catch
     unusable-HIP failures per call. The driver call takes the device-init deadline itself
     (gh-ocannl-1281), wherever it is forced from: [hip_to_code] and the batched compile force it
     ahead of their own guarded discovery, and a direct [Impl] caller reaches them with no
     [Backends.With_device_init_deadline] around it (gh-ocannl-1446). Guarded by [init_lock] rather
     than [lazy] so concurrent cold opens serialize cleanly instead of raising [Lazy.Undefined],
     with the deadline acquired before [init_lock] (gh-ocannl-2561). *)
  let initialized = Atomic.make false
  let init_lock = Stdlib.Mutex.create ()

  let ensure_initialized () =
    if not (Atomic.get initialized) then
      Utils.with_device_init_deadline ~backend_name:name (fun () ->
          Stdlib.Mutex.protect init_lock (fun () ->
              if not (Atomic.get initialized) then (
                Option.iter !Utils.driver_init_test_stall ~f:(fun stall -> stall ());
                Resource_fault_injection.hit
                  ~artifact:
                    (Resource_fault_injection.Host_probe { backend = name; probe = "driver_init" })
                  Hip_driver_before_init;
                quiet_first_call (fun () -> H.init ());
                Atomic.set initialized true)))

  let init_for_inline_tests () =
    try ensure_initialized () with exn when not (Schedule_outcome.is_process_fatal exn) -> ()

  (* Under the inline-test harness, when the session's backend is [hip], force runtime
     initialization at module init: the "HIP Library Path" banner then goes to the runner's own
     stdout instead of the first [%expect] block (no ppx_expect capture is active yet, so the banner
     cannot corrupt or pollute test output). Failures are swallowed — an unusable driver/GPU
     surfaces at [get_device], where [Context.auto]'s fallback can catch it — but not an interrupt
     or the other process-fatal failures: those are not a driver's answer (gh-ocannl-2793). This
     driver entry runs before [Backends.With_device_init_deadline] wraps the module;
     [ensure_initialized]'s own deadline bounds it (gh-ocannl-1281): a wedged driver would otherwise
     hang every inline-test runner in [H.init] with no bound. *)
  let () =
    if
      am_running_inline_tests
      && String.equal "hip"
           (String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:""))
    then init_for_inline_tests ()

  let num_devices () =
    ensure_initialized ();
    H.Device.get_count ()

  (* Per-ordinal initialization state and the opened-device cache (gh-ocannl-2693). See the
     corresponding lock-order and retry note in [Cuda_backend]. *)
  type ordinal_init = { lock : Stdlib.Mutex.t; mutable fifo_initialized : bool }

  let devices_lock = Stdlib.Mutex.create ()
  let devices : (int, device) Hashtbl.t = Hashtbl.create (module Int)
  let published_devices : device list Atomic.t = Atomic.make []
  let ordinal_inits : (int, ordinal_init) Hashtbl.t = Hashtbl.create (module Int)
  let printf_fifo_refusal_reported = Atomic.make false

  let ordinal_init_state ordinal =
    Stdlib.Mutex.protect devices_lock (fun () ->
        Hashtbl.find_or_add ordinal_inits ordinal ~default:(fun () ->
            { lock = Stdlib.Mutex.create (); fifo_initialized = false }))

  (* Lock-free snapshot of fully published devices so [at_exit] never blocks on or re-enters
     [devices_lock] before bounded teardown starts. *)
  let open_devices () = Atomic.get published_devices

  (* Bytes OCANNL has allocated on this device via [Slab], exact rather than the driver's
     granule-quantized [total - free] (gh-ocannl-289). Device-wide across contexts, matching the
     [Context.get_used_memory] contract. *)
  let get_used_memory (device : device) = Slab.used_memory device

  let get_free_and_total_memory (device : device) =
    set_ctx device.dev.primary_context;
    Some (H.Device.get_free_and_total_mem ())

  (* The merge buffer is the device's reserved single-tenant pool (id [merge_buffer_pool_id]); grow
     it in place when a larger node arrives ([Slab.alloc_pool] overwrites the reserved entry). *)
  let opt_alloc_merge_buffer ~size_in_bytes (device : device) : unit =
    if device.merge_buffer_capacity < size_in_bytes || Option.is_none !(device.merge_buffer) then
      Slab.alloc_pool device ~pool_id:merge_buffer_pool_id ~size_in_bytes

  let%track4_sexp finalize_device (device : device) =
    H.Context.set_current device.dev.primary_context;
    H.Context.synchronize ();
    (* gh-ocannl-344: constants are bump-packed, so several cache entries share one constant pool
       slab; free each distinct [pool_id] exactly once (freeing per-entry would double-free / free a
       sub-region pointer). [Slab.free_pool] frees the slab and drops its table entry. *)
    Hashtbl.data device.constant_buffer_cache
    |> List.map ~f:(fun (loc : Backend_intf.buffer_loc) -> loc.pool_id)
    |> List.dedup_and_sort ~compare:Int.compare
    |> List.iter ~f:(fun pool_id ->
        Option.iter Slab.free_pool ~f:(fun free -> free device ~pool_id))

  (* --- Cooperative tile-MMA (rocWMMA) capability, shared by [hardware_limits] and [mma_syntax].
     Requires BOTH the RDNA3/RDNA3.5+ (gfx11/gfx12) wave32 architecture AND discoverable rocWMMA
     headers. Gating both sites matters: [hardware_limits] keeps autotune/scheduling from selecting
     [Tile_mma] where it cannot work, and [mma_syntax] makes a manual [Sched.tensorize] on an
     unsupported device (CDNA gfx9 wave64, a mixed fleet) or a host without rocWMMA decline to the
     scalar fallback rather than emit an uncompilable kernel. Memoized behind [lazy]: device
     enumeration and filesystem probes must not run at module init. *)
  let tile_mma_eligible (a : H.Device.attributes) =
    Hip_limits.is_rdna_wave32 ~gcn_arch_name:a.gcn_arch_name ~warp_size:a.warp_size

  (* Device discovery a compile can force first: under the device-init deadline like the guarded
     entry points (gh-ocannl-1281, [Backends.With_device_init_deadline]). *)
  let all_rdna_wave32 =
    lazy
      (Utils.with_device_init_deadline ~backend_name:name (fun () ->
           let n = num_devices () in
           n > 0
           && Array.for_all
                (Array.init n ~f:(fun ordinal -> H.Device.get_attributes (H.Device.get ~ordinal)))
                ~f:tile_mma_eligible))

  let mma_supported () = Lazy.force all_rdna_wave32 && Option.is_some (rocwmma_include_dir ())

  (* Compilation is backend-wide, not per-context. A compiled artifact may link on any device, so
     the guard must cover the linkable set even when HIPRTC's implicit current-device target is a
     different ordinal. Querying attributes does not switch that current target. The cache uses this
     same set and option selector. *)
  let hiprtc_target_archs () =
    (* Device discovery on every compile: under the device-init deadline (gh-ocannl-1281). *)
    Utils.with_device_init_deadline ~backend_name:name (fun () ->
        Array.init (num_devices ()) ~f:(fun ordinal ->
            (H.Device.get_attributes (H.Device.get ~ordinal)).gcn_arch_name)
        |> Array.to_list)

  (* The options hiprtc compiles [hip_src] with -- the source as assembled, before
     [prepend_conditional_includes]: whether it uses rocWMMA adds that header tree's include path
     and the language level it needs. A function of the source and the device set alone, so the
     kernel code cache keys on it (gh-ocannl-1314). *)
  let hiprtc_options ~target_archs ~extra_options hip_src =
    let uses_rocwmma = C_syntax.source_mentions ~marker:"rocwmma::" hip_src in
    (* hiprtc targets the architecture of the current default device when no [--offload-arch] is
       given. On Linux hiprtc ships built-in HIP headers; on Windows (observed with ROCm 7.1)
       [#include <hip/hip_fp16.h>] is not found without an include path, so point at the SDK's
       include directory ([hip_sdk_include_dir]: the no-spaces junction conf-hip-config creates for
       hipjit, falling back to HIP_PATH, /opt/rocm or /usr). The -I is only added when the directory
       exists, so a Linux box with no SDK tree keeps hiprtc's built-in headers. *)
    let hip_include_opt = hip_include_options () in
    (* rocWMMA include dir, only for tensor-core kernels ([rocwmma_include_dir] finds the dir
       holding [rocwmma/rocwmma.hpp]). *)
    let rocwmma_include_opt = if uses_rocwmma then rocwmma_include_options () else [] in
    (* gh-ocannl-735: hiprtc otherwise reassociates ordinary scalar bf16/f16 recurrences differently
       across loop, repeated-statement and scope-local spellings. [Compiler_options.hiprtc] keeps
       the narrow override -- and the infinity sentinels the masked-softmax path emits as values --
       after fast math at compiler scope, covering operators parsed in the HIP headers; its complete
       option matrix is tested without hipjit in arrayjit/test. *)
    Compiler_options.hiprtc ~target_archs ~hip_include_options:hip_include_opt
      ~rocwmma_include_options:rocwmma_include_opt ~uses_rocwmma
      ~fast_math:(Cuda_like_config.hip_fast_math ())
      ~with_debug:(Utils.with_runtime_debug ())
      ~with_line_info:Utils.settings.output_debug_files_in_build_directory ~extra_options ()

  let with_conditional_includes hip_src =
    C_syntax.prepend_conditional_includes
      ~conditional_includes:Cuda_like_config.Hip.conditional_includes hip_src

  let write_source_artifact ?suffix ~name hip_src =
    if Utils.settings.output_debug_files_in_build_directory then (
      let build_file =
        Utils.open_build_file ?suffix ~extension:Backend_intf.hip_facts.source_extension name
      in
      Stdio.Out_channel.output_string build_file.oc hip_src;
      build_file.finalize ())

  (* One hiprtc program. [log_header] opens the [.hip_log] artifact: the kernel cache's account of
     which kernels this program compiled. *)
  let%diagn2_sexp compile_program ?suffix ~name ?(log_header = "") ~options hip_src =
    let name_hip =
      Utils.routine_artifact_name ?suffix ~extension:Backend_intf.hip_facts.source_extension name
    in
    [%log "compiling to a code object"];
    (* [with_debug] only asks hiprtc to keep the compilation log on a SUCCESSFUL compile (a failing
       one carries its log in the exception either way), and the only reader of that log is the
       [.hip_log] build file written just below -- so it wants exactly the flag that writes it. The
       [|| log_level > 0] disjunct it used to carry made the log's retention hostage to a verbosity
       knob that nothing here consults (gh-ocannl-595). *)
    let with_debug = Utils.settings.output_debug_files_in_build_directory in
    record_comgr_env_once ();
    warn_if_hip_path_shadowed ();
    let code =
      C_syntax.with_compiler_options ~compiler:"hiprtc" ~options
        ~enrich:(fun exn ~suffix ->
          match exn with
          | Hiprtc.Hiprtc_error { status; message } ->
              Some (Hiprtc.Hiprtc_error { status; message = message ^ suffix })
          | _ -> None)
        (fun () -> Hiprtc.compile_to_code ~hip_src ~name:name_hip ~options ~with_debug)
    in
    if Utils.settings.output_debug_files_in_build_directory then (
      let oc =
        Stdio.Out_channel.create ~binary:true
        @@ Utils.routine_artifact_path ?suffix ~extension:".hsaco" name
      in
      Stdio.Out_channel.output_string oc @@ Hiprtc.string_from_code code;
      Stdio.Out_channel.flush oc;
      Stdio.Out_channel.close oc;
      let oc =
        Out_channel.open_text @@ Utils.routine_artifact_path ?suffix ~extension:".hip_log" name
      in
      Stdio.Out_channel.output_string oc log_header;
      Stdio.Out_channel.output_string oc @@ Option.value ~default:"" (Hiprtc.compilation_log code);
      Stdio.Out_channel.flush oc;
      Stdio.Out_channel.close oc);
    code

  let hip_to_code ~name hip_src =
    let options =
      ensure_initialized ();
      hiprtc_options ~target_archs:(hiprtc_target_archs ())
        ~extra_options:(Cuda_like_config.hip_extra_compile_options ())
        hip_src
    in
    let hip_src = with_conditional_includes hip_src in
    write_source_artifact ~name hip_src;
    compile_program ~name ~options hip_src

  let hiprtc_status_name status =
    match Hiprtc.sexp_of_result status with Sexp.Atom atom -> atom | sexp -> Sexp.to_string sexp

  let hiprtc_rejected_input status =
    match hiprtc_status_name status with
    | "HIPRTC_ERROR_COMPILATION" | "HIPRTC_ERROR_INVALID_OPTION" -> true
    | _ -> false

  (* ROCm can use the same status for bad options and rejected source. Diagnose inside the compile
     lock, where the exact options of the failed group are available and before routine name
     attribution. A successful probe without the extra flags isolates them as the cause. *)
  let diagnose_compile_options ~options ~extra_options exn =
    match exn with
    | Hiprtc.Hiprtc_error { status; message }
      when (not (List.is_empty extra_options)) && hiprtc_rejected_input status -> (
        let probe options =
          let hip_src = {|extern "C" __global__ void ocannl_hiprtc_options_probe() {}|} in
          record_comgr_env_once ();
          match
            Hiprtc.compile_to_code ~hip_src ~name:"ocannl_hiprtc_options_probe.hip" ~options
              ~with_debug:false
          with
          | _ -> Ok ()
          | exception Hiprtc.Hiprtc_error { status; message } -> Error (status, message)
        in
        match probe options with
        | Error (status, probe_output) when hiprtc_rejected_input status -> (
            (* [Compiler_options.hiprtc] appends the configured extra options verbatim. *)
            let base_options =
              List.take options (List.length options - List.length extra_options)
            in
            match probe base_options with
            | Error _ -> None
            | Ok () ->
                let cause =
                  Schedule_outcome.Backend_rejected
                    {
                      backend = name;
                      stage = Schedule_outcome.toolchain_stage;
                      severity = Schedule_outcome.Configuration;
                      detail =
                        [%string
                          "OCANNL hip backend: hiprtc rejected a trivial kernel with \
                           hip_extra_compile_options. The probe compiled with the extra options \
                           removed.\n\
                           Probe output:\n\
                           %{probe_output}\n\
                           Original compiler output:\n\
                           %{message}"];
                    }
                in
                Some (Schedule_outcome.Cause_at (Schedule_outcome.Backend_compile, cause)))
        | _ -> None)
    | _ -> None

  let run_options () =
    (* NOTE: on the AMD platform these are accepted for CUDA-driver-API compatibility but mostly
       ignored by [hipModuleLoadDataEx]. *)
    if Utils.with_runtime_debug () then
      H.Module.[ GENERATE_DEBUG_INFO true; GENERATE_LINE_INFO true ]
    else []

  let load_module ~options code =
    let m = H.Module.load_data_ex code options in
    Alloc_census.count_module_loaded ();
    Stdlib.Gc.finalise (fun _ -> Alloc_census.count_module_unloaded ()) m;
    m

  let timing_phase_period (a : H.Device.attributes) =
    let arch = List.hd_exn (String.split a.gcn_arch_name ~on:':') in
    if
      Stdlib.Sys.unix && String.equal arch "gfx1102" && (not a.integrated) && a.warp_size = 32
      && a.multiprocessor_count = 16
    then Some (2 * a.multiprocessor_count)
    else None

  (* ROCclr can dispatch a blit on the timing queue even for a host copy. Reading probe results
     through another HIP copy could itself rotate the phase we just read. hipjit does not expose
     mapped host allocation, so use the runtime's host-memory entry points on the measured
     platform. *)
  module Mapped_phase_memory = struct
    open Ctypes
    module Runtime = Hipjit_loader.Foreign (Hip_ffi.C)

    exception Unavailable of string

    let check call status =
      if status <> 0 then
        raise (Unavailable (Printf.sprintf "%s failed with HIP status %d" call status))

    let allocate workgroups =
      let malloc =
        Runtime.foreign "hipHostMalloc" (ptr (ptr void) @-> size_t @-> uint @-> returning int)
      in
      let device_pointer =
        Runtime.foreign "hipHostGetDevicePointer"
          (ptr (ptr void) @-> ptr void @-> uint @-> returning int)
      in
      (* The loader resolves each binding on its first call. Check the release path before acquiring
         memory, as its first call might otherwise be at process exit. *)
      let free_name = "hipHostFree" in
      (match Hipjit_loader.missing_symbols Hip_ffi.C.library [ free_name ] with
      | [] -> ()
      | _ -> raise (Unavailable ("undefined symbol: " ^ free_name)));
      let free = Runtime.foreign free_name (ptr void @-> returning int) in
      let host = allocate (ptr void) null and device = allocate (ptr void) null in
      let bytes_int = workgroups * sizeof uint32_t in
      let artifact = Resource_fault_injection.Host_registration { bytes = bytes_int } in
      let bytes = Unsigned.Size_t.of_int bytes_int in
      let hip_host_malloc_mapped = Unsigned.UInt.of_int 0x2 in
      check "hipHostMalloc" (malloc host bytes hip_host_malloc_mapped);
      let host_address = !@host in
      let release () = check "hipHostFree" (free host_address) in
      match
        Resource_fault_injection.hit ~artifact Hip_mapped_memory_before_device_ptr;
        check "hipHostGetDevicePointer" (device_pointer device host_address Unsigned.UInt.zero);
        raw_address_of_ptr !@device |> Nativeint.to_int64 |> Unsigned.Size_t.of_int64
      with
      | address -> (from_voidp uint32_t host_address, address, release)
      | exception exn ->
          let backtrace = Stdlib.Printexc.get_raw_backtrace () in
          (try
             release ();
             Resource_fault_injection.hit ~artifact Hip_mapped_memory_after_release
           with Unavailable _ -> ());
          Stdlib.Printexc.raise_with_backtrace exn backtrace
  end

  let allocate_mapped_phase_memory_for_test workgroups =
    let _, _, release = Mapped_phase_memory.allocate workgroups in
    release

  let compile_timing_phase_probe ~arch ~workgroups =
    (* On gfx1102 a 64-thread group uses both SIMDs of its starting pair. The first wave's SIMD id
       in HW_ID1 (register 23, bits 9:8) tells which pair was assigned. A null result pointer gives
       the padding dispatch precisely the probe's launch shape. *)
    let hip_src =
      {|
#include <hip/hip_runtime.h>
extern "C" __global__ void ocannl_timing_phase(unsigned int* ids) {
    if (ids && threadIdx.x == 0)
        ids[blockIdx.x] = __builtin_amdgcn_s_getreg((31 << 11) | 23);
}
|}
    in
    let options = ("--offload-arch=" ^ arch) :: hip_include_options () in
    record_comgr_env_once ();
    warn_if_hip_path_shadowed ();
    let code =
      Hiprtc.compile_to_code ~hip_src ~name:"ocannl_timing_phase.hip" ~options ~with_debug:false
    in
    let run_module = load_module ~options:[] code in
    let kernel = H.Module.get_function run_module ~name:"ocannl_timing_phase" in
    let host_ids, device_address, release_host_ids = Mapped_phase_memory.allocate workgroups in
    {
      workgroups;
      kernel;
      host_ids;
      device_address;
      release_host_ids;
      reported_unrecognized_phase = false;
    }

  let make_timing_phase_probe ~arch ~period primary_context =
    Option.map period ~f:(fun workgroups ->
        match
          set_ctx primary_context;
          compile_timing_phase_probe ~arch ~workgroups
        with
        | probe -> Ok probe
        | exception
            (( Mapped_phase_memory.Unavailable _ | Failure _ | Hipjit_loader.Library_not_found _
             | H.Hip_error _ | Hiprtc.Hiprtc_error _ ) as exn) ->
            (* The probe is optional and hasn't submitted anything. Cache its absence for this
               runner so a private compilation or pinned memory failure leaves timing usable. *)
            let reason = Exn.to_string exn in
            Stdio.eprintf "hip: timing queue probe unavailable: %s\n%!" reason;
            Error reason)

  let align_timing_queue (device : device) ~await =
    Stdlib.Mutex.protect device.dev.timing_phase_lock (fun () ->
        match Lazy.force device.dev.timing_phase_probe with
        | None -> None
        | Some (Error reason) -> Some (Error reason)
        | Some (Ok ({ workgroups; kernel; host_ids; device_address; _ } as probe)) ->
            set_ctx device.dev.primary_context;
            let launch count address =
              H.Stream.launch_kernel kernel ~grid_dim_x:count ~block_dim_x:64 ~shared_mem_bytes:0
                device.runner [ H.Stream.Size_t address ];
              await ()
            in
            let ids = Ctypes.CArray.from_ptr host_ids workgroups in
            for i = 0 to workgroups - 1 do
              Ctypes.CArray.set ids i Hip_timing_phase.unread_sentinel
            done;
            launch workgroups device_address;
            (* One full cycle leaves the phase where it found it. The odd-to-even transition is the
               distance to the first WGP of the clean phase, with every pair starting even. Pair
               membership uses the low bit of the SIMD id and ignores its order within a pair. *)
            let ids = Array.init workgroups ~f:(Ctypes.CArray.get ids) in
            let padding = Hip_timing_phase.padding ids in
            (match padding with
            | Some pad when pad > 0 -> launch pad Unsigned.Size_t.zero
            | Some _ -> ()
            | None ->
                (* Other dispatch shapes can leave a distribution that the measured rotation does
                   not explain. Keep the candidate runnable without guessing a pad. *)
                if not probe.reported_unrecognized_phase then (
                  probe.reported_unrecognized_phase <- true;
                  Stdio.eprintf
                    "hip: %s timing probe saw an unrecognized SIMD-pair phase; some timings may \
                     retain queue-phase bias\n\
                     %!"
                    (get_name device)));
            Some (Ok { Hip_timing_phase.ids; padding }))

  (* gh-ocannl-1445: a graph-captured routine's instantiated graphs, by capture key, in FIFO order
     for eviction (see [sequence_segments]). Destroyed when each release unit of the routine's
     context is released ([destroy_graphs], one of its [routine_releases]) and at process exit,
     before the device's stream (below), not only on eviction: an undestroyed [hipGraphExec] at exit
     is what kept ROCr's [SharedSignalPool] leak report coming back with graph capture on
     (gh-ocannl-1370). *)
  type graph_cache = {
    graphs_device : device;
    routine_name : string;
    uses_merge_buffer : bool;
    cache : (string, H.Graph.exec) Hashtbl.t;
    order : string Queue.t;
    mutable undestroyed : (string * H.Graph.exec) list;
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
            H.Stream.synchronize g.graphs_device.runner;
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
        H.Graph.exec_destroy exec;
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

  (* gh-ocannl-1036: destroy each device's stream at process exit. A HIP stream that is never
     destroyed makes the ROCm runtime report its 77 signals as leaked on stderr when the process
     ends; the GC finalizer above does not run at exit, and would not destroy the stream if it did.
     [H.Stream.destroy] synchronizes unboundedly, so it is called only once [is_ready] says there is
     nothing to wait for (see [Utils.bounded_exit_teardown]). Registered at module initialization,
     not when the first device opens: [at_exit] handlers run most-recent first, and every module
     that can reach this backend initializes after this one, so every handler that might still use a
     stream runs before the streams go. The device records stay in [devices], so no GC finalizer
     reaches a destroyed stream, and [H.Stream.destroy] is idempotent anyway. A process that never
     opened a device finds [devices] empty and does nothing. One bound covers every device. *)
  let () =
    Stdlib.at_exit (fun () ->
        let devs = open_devices () in
        if not (List.is_empty devs) then
          ignore
            (Utils.bounded_exit_teardown
               (List.map devs ~f:(fun (device : device) : Utils.exit_teardown_resource ->
                    {
                      what = [%string "the HIP stream of device %{device.ordinal#Int}"];
                      is_idle =
                        (fun () ->
                          set_ctx device.dev.primary_context;
                          H.Stream.is_ready device.runner);
                      teardown =
                        (fun () ->
                          (* gh-ocannl-1445, gh-ocannl-3073: destroy the device's cached graphs
                             first, then any instantiated [hipGraphExec] whose [graph_cache] was
                             already garbage-collected while the exec survived on the heap (e.g.
                             promoted across a minor GC via [stream.args_lifetimes] and never
                             finalized before exit), then the device's stream. Because [hipjit]
                             registers [Gc.finalise exec_destroy] on each exec, OCaml keeps the exec
                             reachable in the finalizer queue until its finalizer runs, so
                             [device.dev.graph_execs] cannot clear its weak cell before
                             [hipGraphExecDestroy] has been invoked; [H.Graph.exec_destroy] is
                             idempotent for execs already destroyed by [destroy_graphs] or earlier
                             eviction. Every cache and exec is attempted, and the stream is
                             destroyed whatever they raise. *)
                          Exn.protect
                            ~f:(fun () ->
                              let cache_teardowns =
                                Backend_impl.Weak_registry.live graph_caches
                                |> List.filter ~f:(fun g -> phys_equal g.graphs_device device)
                                |> List.map ~f:(fun g () -> destroy_graphs g)
                              in
                              let exec_teardowns =
                                Backend_impl.Weak_registry.live device.dev.graph_execs
                                |> List.map ~f:(fun exec () ->
                                    set_ctx device.dev.primary_context;
                                    H.Graph.exec_destroy exec)
                              in
                              Backend_impl.attempt_each (cache_teardowns @ exec_teardowns))
                            ~finally:(fun () ->
                              H.Stream.destroy device.runner;
                              if Lazy.is_val device.dev.timing_phase_probe then
                                Option.iter
                                  (Lazy.force device.dev.timing_phase_probe)
                                  ~f:(Result.iter ~f:(fun probe -> probe.release_host_ids ()))));
                    }))
              : Utils.exit_teardown_outcome list))

  (* Scratch validation runs on every link. Re-entering the driver there caused contention when
     several HIP processes shared an iGPU. Cache only successful reads so a transient failure in an
     optional timing identity lookup can be retried. *)
  let device_attributes =
    let cache = Hashtbl.create (module Int) in
    let lock = Stdlib.Mutex.create () in
    fun ~ordinal dev ->
      match Stdlib.Mutex.protect lock (fun () -> Hashtbl.find cache ordinal) with
      | Some attrs -> attrs
      | None ->
          (* Guarded callers may already own the deadline (gh-ocannl-1281). Take it before locking
             the cache on a miss, then recheck in case another caller filled it. *)
          Utils.with_device_init_deadline ~backend_name:name (fun () ->
              Stdlib.Mutex.protect lock (fun () ->
                  Hashtbl.find_or_add cache ordinal ~default:(fun () -> H.Device.get_attributes dev)))

  let%track3_sexp get_device ~(ordinal : int) : device =
    let n = num_devices () in
    (* See the corresponding note in [Cuda_backend.get_device]. *)
    if n = 0 then
      raise
      @@ Backend_intf.Backend_unavailable
           { backend = name; detail = "the driver reports no HIP devices" };
    if ordinal < 0 || n <= ordinal then
      invalid_arg [%string "Exec_as_hip.get_device %{ordinal#Int}: not enough devices"];
    match Stdlib.Mutex.protect devices_lock (fun () -> Hashtbl.find devices ordinal) with
    | Some device -> device
    | None ->
        let init_state = ordinal_init_state ordinal in
        Stdlib.Mutex.protect init_state.lock (fun () ->
            match Stdlib.Mutex.protect devices_lock (fun () -> Hashtbl.find devices ordinal) with
            | Some device -> device
            | None ->
                let dev = H.Device.get ~ordinal in
                let primary_context : H.Context.t = H.Context.get_primary dev in
                let timing_phase_probe =
                  lazy
                    (let attrs = device_attributes ~ordinal dev in
                     make_timing_phase_probe ~arch:attrs.gcn_arch_name
                       ~period:(timing_phase_period attrs) primary_context)
                in
                let timing_phase_lock = Stdlib.Mutex.create () in
                let graph_execs = Backend_impl.Weak_registry.create () in
                let dev =
                  { dev; primary_context; timing_phase_probe; timing_phase_lock; graph_execs }
                in
                set_ctx primary_context;
                if Utils.debug_log_from_routines () && not init_state.fifo_initialized then
                  Utils.registered_int_or_unset ~arg_name:"hip_printf_fifo_size"
                  |> Option.iter ~f:(fun size ->
                      if size <= 0 then
                        raise
                          (Utils.Invalid_config_value
                             {
                               key = "hip_printf_fifo_size";
                               value = Int.to_string size;
                               expected = "a positive integer (bytes), or nothing to leave it unset";
                             });
                      try H.Context.(set_limit PRINTF_FIFO_SIZE) size
                      with
                      | H.Hip_error { status; message }
                      when match H.sexp_of_result status with
                           | Sexp.Atom "HIP_ERROR_UNSUPPORTED_LIMIT" -> true
                           | _ -> false
                      ->
                        (* gh-ocannl-2747: AMD's ROCm runtime does not implement
                           [hipLimitPrintfFifoSize] (HIP-on-NVIDIA does). The key only sizes a debug
                           buffer, so its refusal must not fail the device open; the runtime keeps
                           its own FIFO size. Every ordinal refuses alike, so say it once. *)
                        if not (Atomic.exchange printf_fifo_refusal_reported true) then
                          Stdio.eprintf
                            "hip: ignoring hip_printf_fifo_size=%d: the HIP runtime does not \
                             support hipLimitPrintfFifoSize (%s: HIP_ERROR_UNSUPPORTED_LIMIT)\n\
                             %!"
                            size message);
                init_state.fifo_initialized <- true;
                (* gh-ocannl-1370: an assertions-enabled ROCr prints one [time stamps may be
                   invalid.] per recorded event, and events need a device and its stream, so the C
                   stderr is replaced by the collapsing stream here, once a HIP device is confirmed
                   -- never in a process that probed HIP and fell back to another backend
                   ([Context.auto] with no HIP device). Serialized under [devices_lock] so
                   concurrent opens of distinct ordinals cannot race on the lazy thunk. *)
                Stdlib.Mutex.protect devices_lock (fun () ->
                    ignore (Lazy.force Utils.c_stderr_noise_collapsed : bool));
                (* With one compute stream per device, the runner (HIP stream) is created with the
                   device. *)
                let hip_stream = H.Stream.create ~non_blocking:true () in
                let result = make_device dev hip_stream ~ordinal in
                Stdlib.Gc.finalise finalize_device result;
                Stdlib.Mutex.protect devices_lock (fun () ->
                    Hashtbl.set devices ~key:ordinal ~data:result;
                    Atomic.set published_devices (Hashtbl.data devices));
                result)

  let await (device : device) : unit =
    set_ctx device.dev.primary_context;
    (* Device-side [printf] is buffered outside the stream. On ROCm, stream synchronization can
       return while the printf FIFO is still being copied to host stdout; use device synchronization
       while routine logging is enabled so callers may safely close or restore stdout afterward. *)
    if Utils.debug_log_from_routines () then H.Context.synchronize ()
    else H.Stream.synchronize device.runner

  let is_idle (device : device) = H.Stream.is_ready device.runner

  (* Transfers take {!Backend_intf.buffer_loc} and resolve to the concrete device pointer here,
     against the device's private pool table. We pass [~length] explicitly to [memcpy_H_to_D] /
     [memcpy_D_to_H]: without it the hipjit impl computes [size_in_bytes = full_size - offset],
     which would reduce the copy to 0 bytes when the tensor is placed at an offset equal to its own
     size (the common bump-packed case). *)
  let from_host ~dst ~dst_loc hosted =
    set_ctx @@ ctx_of dst;
    let base = Slab.resolve_pool dst.device dst_loc in
    let f src =
      let full_bytes = Bigarray.Genarray.size_in_bytes src in
      let elem_bytes = Bigarray.kind_size_in_bytes (Bigarray.Genarray.kind src) in
      H.Stream.memcpy_H_to_D ~length:(full_bytes / elem_bytes) ~dst_offset:dst_loc.offset ~dst:base
        ~src dst.device.runner
    in
    Ndarray.apply { f } hosted

  let to_host ~src ~src_loc hosted =
    set_ctx @@ ctx_of src;
    let base = Slab.resolve_pool src.device src_loc in
    let f dst =
      let full_bytes = Bigarray.Genarray.size_in_bytes dst in
      let elem_bytes = Bigarray.kind_size_in_bytes (Bigarray.Genarray.kind dst) in
      H.Stream.memcpy_D_to_H ~length:(full_bytes / elem_bytes) ~src_offset:src_loc.offset ~dst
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
        H.Stream.memcpy_D_to_D ~size_in_bytes ~dst_offset ~src_offset ~dst:dst_base ~src:src_base
          dst.device.runner
      else
        (* Note: unlike CUDA, HIP identifies peers by device rather than by context. *)
        H.Stream.memcpy_peer ~size_in_bytes ~dst_offset ~src_offset ~dst:dst_base
          ~dst_device:dst.device.dev.dev ~src:src_base ~src_device:src.device.dev.dev
          dst.device.runner
    in
    match (into_merge_buffer, dst_loc) with
    | No, None -> invalid_arg "Hip_backend.device_to_device: missing dst_loc"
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

  (* One hiprtc program's code object. [program_id] identifies it, so a batch whose kernels come
     from the same program loads it once ([link_batch]). With the kernel code cache (gh-ocannl-1314)
     the kernels of one batch can come from several programs: the ones it reused from earlier
     compiles, and the one program it compiled its cache misses into. *)
  type program = { program_id : int; code : Hiprtc.compile_to_code_result } [@@deriving sexp_of]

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

  module Hip_syntax_config (Input : sig
    val procs : Low_level.t array
  end) =
  struct
    include
      Cuda_like_config.Make
        (struct
          include Cuda_like_config.Hip

          let builtins = Builtins_hip.builtins
        end)
        (Input)

    (* gh-ocannl-663: serial-rendered reduction accumulators mirror the mma legs' residency. Unlike
       CUDA, RDNA WMMA has genuine bf16 (and f16) accumulator variants and the uniform 16-bit
       triples are seeded, so wherever the policy keeps the narrow ARM a 16-bit accumulator keeps
       its storage residency too — widening only the serial legs would re-introduce the
       serial-vs-mma width dependence gh-ocannl-639 removes. Which arm the policy picks is the
       residency: f16 is WIDE unless an explicit [Fp16_narrow] (gh-ocannl-2195; the profiles'
       [Fp16_prefer_narrow] is floored to wide here, gh-ocannl-2233); bf16 is WIDE unless
       [Bf16_narrow] (gh-ocannl-1051, below). fp8 has an accumulator format on no backend (its
       serial arithmetic already bridges through float per operator), so it follows the CPU policy:
       f32 residency, one narrowing per nest, governed by the same [narrow_compute_f32] knob.

       Under [Numerics.Fp16_wide] (gh-ocannl-680) f16 accumulators reside in f32 here too, and the
       mma legs follow — not by being withheld, but by swapping arms: [mma_combo] renders the
       uniform-f16 combination against a [float] accumulator fragment, converting at the [d]
       boundary (gh-ocannl-789), so width stays schedule-uniform WITH the tensor unit rather than
       against it, and [mma_f16_wide_acc_scopes] advertises both emission scopes.
       [Numerics.Bf16_wide] does the same for bf16 (gh-ocannl-838) — the uniform-bf16 arm swaps to
       an f32 accumulator fragment — which is what takes the uniform-bf16 legs off gfx11's
       bf16-accumulate WMMA, whose result is not exactly rounded. Since gh-ocannl-1051 [Bf16_auto]
       resolves wide here too ([Hip_mma.bf16_accum_wide]); only [Bf16_narrow] keeps bf16 storage
       residency. Likewise [Fp16_auto] since gh-ocannl-2195 and [Fp16_prefer_narrow] since
       gh-ocannl-2233 ([Hip_mma.fp16_accum_wide]); only an explicit [Fp16_narrow] keeps f16 storage
       residency and the f16-accumulate WMMA. *)
    let accum_prec prec =
      match prec with
      | Ops.Half_prec _ when Hip_mma.fp16_accum_wide () -> Ops.single
      | Ops.Bfloat16_prec _ when Hip_mma.bf16_accum_wide () -> Ops.single
      | Ops.Fp8_prec _ when (Numerics.get ()).Numerics.narrow_compute_f32 -> Ops.single
      | _ -> prec

    (* --- Shared rocWMMA tile-MMA vocabulary, used by both [mma_syntax] and [mma_fragment_syntax].
       The combination table lived in both hooks verbatim before gh-ocannl-789 added an arm to it;
       one copy is what keeps a new arm from reaching only half the emission (the two hooks' guards
       are required to accept together). The tile, the fragment types and the combination table both
       hooks consult ([Hip_mma.tile], [Hip_mma.frag_typ], [Hip_mma.mma_accumulator]: per storage
       triple, the accumulator fragment's precision and the wmma leading-dimension multiples for a/b
       and for d) are device-free in [Hip_mma], beside the descriptor they must correspond to
       (gh-ocannl-1246). *)

    (* rocWMMA's element type for a precision. It need not be textually identical to the node's own
       C type ([__half] / [__hip_bfloat16]), so the operand pointers are [reinterpret_cast] to it at
       each call site. *)
    let rocwmma_elt = function
      | Ops.Single_prec _ -> "float"
      | Ops.Half_prec _ -> "rocwmma::float16_t"
      | Ops.Bfloat16_prec _ -> "rocwmma::bfloat16_t"
      | prec -> invalid_arg ("Hip_backend.rocwmma_elt: " ^ Ops.prec_string prec)

    (* (a/b fragment element type, accumulator fragment element type, [d] STORAGE element type) of
       [Hip_mma.mma_accumulator]'s arm. Whether a call renders at all is [rocwmma_accepts]'. *)
    let mma_combo ~a_prec ~b_prec ~d_prec =
      Option.map (Hip_mma.mma_accumulator ~a_prec ~b_prec ~d_prec) ~f:(fun (acc_prec, _, _) ->
          (rocwmma_elt a_prec, rocwmma_elt acc_prec, rocwmma_elt d_prec))

    (* The one acceptance predicate of the three rocWMMA sites below ([Hip_mma.accepts],
       gh-ocannl-1456), behind the device gate. A [`Fragment] operand is never an addressed one. *)
    let rocwmma_accepts ~a_prec ~b_prec ~d_prec ~m ~n ~k ~d ~a:(lda, a_space, a_layout)
        ~b:(ldb, b_space, b_layout) =
      let place space layout =
        match space with
        | `Fragment _ -> None
        | (`Device | `Shared | `Thread) as space -> Some (space, layout)
      in
      mma_supported ()
      &&
      match (place a_space a_layout, place b_space b_layout) with
      | Some a, Some b -> Hip_mma.accepts ~a_prec ~b_prec ~d_prec ~m ~n ~k ~d ~a:(lda, a) ~b:(ldb, b)
      | _ -> false

    (* A destination as [Hip_mma.accepts] takes it: a [`Fragment] one is the resident fragment array
       of an update-only statement, any other an addressed operand. *)
    let rocwmma_d ~ldd space layout =
      match space with
      | `Fragment _ -> `Resident layout
      | (`Device | `Shared | `Thread) as space -> `Addressed (ldd, (space, layout))

    let mma_arm = Hip_mma.mma_arm

    (* gh-ocannl-1456: how [Hip_mma.k_loop_lines], which both hooks render, loads its operands. *)
    let mma_operand_loads = Hip_mma.operand_loads
    let mma_operand_fragments = Hip_mma.operand_fragments

    (* The [d] boundary of the [mt] x [nt] accumulator-fragment array [acc]: [`Load] brings the
       destination's 16x16 blocks at [__mma_dp] into [acc[__mi][__ni]], [`Store] writes them back.
       Where the accumulator element type is the destination's storage type this is rocWMMA's own
       load/store per block, exactly as before gh-ocannl-789.

       Where they differ -- the wide-f16 and wide-bf16 arms, a [float] accumulator over a 16-bit
       storage destination -- neither rocWMMA call is type-correct, so each element crosses the
       boundary with a scalar conversion at the coordinate the ACCUMULATOR FRAGMENT TYPE ITSELF
       names (gh-ocannl-1064, the port of CUDA's gh-ocannl-925 [wmma_d_boundary_lines]): each lane
       [load_matrix_sync]s the row-major table [ocannl_wmma_rc16] (entry [16 * row + col] holds that
       very number, exact in f32) into a fragment of exactly [acc]'s type, after which [x[i]] of
       that fragment names the (row, col) that [x[i]] of every fragment of that type holds. This
       relies only on [load_matrix_sync]'s contract and on the position being a property of the type
       and lane, not of the data -- which [mma_sync] itself requires.

       NOT the element copy through a destination-typed staging fragment that gh-ocannl-789 shipped.
       That copy assumed the [float] and 16-bit accumulator fragments place [x[i]] at the same
       coordinate, and rocWMMA says the opposite: its [fragment] class is documented with "vector
       elements have no guaranteed order or locality", and the accumulator's register layout is a
       template of the element type ([MmaDimSelector<BlockDim, DataT>] and
       [RegisterLayout::MmaAcc<MmaDim, DataT, ...>] in [rocwmma/internal/io_layout.hpp]). The copy
       happened to be right on gfx1151 and gfx1102 (gh-ocannl-838's k-split discriminators read the
       wide values bitwise), which is evidence about that rocWMMA release on those devices only. The
       table costs one cached fragment load per boundary, twice per fragment scope. *)
    let mma_d_boundary_lines ~dir ~acc_typ ~d_typ ~acc ~ldd ~mt ~nt =
      let nest body =
        [
          Printf.sprintf "for (int __mi = 0; __mi < %d; ++__mi) {" mt;
          Printf.sprintf "  for (int __ni = 0; __ni < %d; ++__ni) {" nt;
        ]
        @ List.map ~f:(fun l -> "    " ^ l) body
        @ [ "  }"; "}" ]
      in
      if String.equal acc_typ d_typ then
        let ptr =
          Printf.sprintf "__mma_dp + __mi * %d * %d + __ni * %d" Hip_mma.tile ldd Hip_mma.tile
        in
        let blk = acc ^ "[__mi][__ni]" in
        nest
          [
            (match dir with
            | `Load ->
                Printf.sprintf "rocwmma::load_matrix_sync(%s, %s, %d, rocwmma::mem_row_major);" blk
                  ptr ldd
            | `Store ->
                Printf.sprintf "rocwmma::store_matrix_sync(%s, %s, %d, rocwmma::mem_row_major);" ptr
                  blk ldd);
          ]
      else
        let cell =
          Printf.sprintf "__mma_dp[(__mi * %d + (__rc >> 4)) * %d + __ni * %d + (__rc & 15)]"
            Hip_mma.tile ldd Hip_mma.tile
        in
        let elt = Printf.sprintf "%s[__mi][__ni].x[__ei]" acc in
        [
          "{ /* rocwmma converted d boundary: coordinates from ocannl_wmma_rc16 */";
          Printf.sprintf "  %s __mma_rc;" (Hip_mma.frag_typ "accumulator" acc_typ None);
          "  rocwmma::load_matrix_sync(__mma_rc, ocannl_wmma_rc16, 16, rocwmma::mem_row_major);";
        ]
        @ List.map
            ~f:(fun l -> "  " ^ l)
            (nest
               [
                 "for (int __ei = 0; __ei < (int)__mma_rc.num_elements; ++__ei) {";
                 "  const int __rc = (int)__mma_rc.x[__ei];";
                 (match dir with
                 | `Load -> Printf.sprintf "  %s = (%s)%s;" elt acc_typ cell
                 | `Store -> Printf.sprintf "  %s = (%s)%s;" cell d_typ elt);
                 "}";
               ])
        @ [ "}" ]

    (* Tensorize-mma T3, HIP counterpart of the CUDA wmma rendering: cooperative tile-MMA emission
       for [Low_level.Tile_mma] via rocWMMA -- ROCm's header-compatible analogue of nvcuda::wmma, so
       the fragment/load/mma/store shape mirrors cuda_backend.ml almost verbatim. The extent-32 lane
       loop binds threadIdx.x, so the 32 consecutive .x threads reaching the statement form the
       cooperating RDNA wavefront (wave32); 16x16x16 fragment blocks stay resident across the whole
       [k] extent. Supported combinations on RDNA3 / RDNA3.5 WMMA: f16 x f16 -> f32 (flagship), f16
       x f16 -> f16, bf16 x bf16 -> f32, bf16 x bf16 -> bf16. RDNA WMMA has no f32-input (tf32-like)
       shape, so uniform f32 stays on the scalar path -- unlike Metal [simdgroup_matrix], which does
       f32. Declines (the barrier-bracketed lane-0 fallback renders instead) on: other precision
       combinations, extents not multiples of 16, leading dimensions violating the 16-element-tile
       stride constraint, and thread-space operands (per-thread stacks are not a jointly-owned
       tile). Also declines (via [mma_supported] in the guard below) when the target is not
       RDNA3+/wave32 or rocWMMA headers are absent: a manual [Sched.tensorize] reaches this hook
       even where [hardware_limits.mma] is [None], so the capability check cannot live in
       [hardware_limits] alone. Verified on gfx1151 (Radeon 8060S, RDNA3.5) under hiprtc via
       schedule_mma_matmul: the f16 -> f16 combination compiles and executes and matches the serial
       twin bitwise (on same-sign products only: gfx11's WMMA instruction itself leaves a residue of
       about 2^-24 where products cancel, so a signed exact-zero cell comes back as a subnormal,
       gh-ocannl-1420, [tools/hip_wmma_sign_probe.hip]); the bf16 and f16 -> f32 combinations take
       the same rocWMMA template path, differing only in fragment element type. rocWMMA
       (header-only) is cloned under %LOCALAPPDATA%/rocwmma since it is not in the ROCm 7.1 Windows
       SDK. [hip_to_code] injects the header and -std=c++17 only when a kernel actually uses it, so
       non-tensor-core kernels are unaffected and do not require rocWMMA to be present. *)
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
          let tile = Hip_mma.tile in
          let combo = mma_combo ~a_prec ~b_prec ~d_prec in
          (* Asked only where the triple has an arm, as the device gate always was. *)
          let accepted () =
            rocwmma_accepts ~a_prec ~b_prec ~d_prec ~m ~n ~k ~d:(rocwmma_d ~ldd d_space d_layout)
              ~a:(lda, a_space, a_layout) ~b:(ldb, b_space, b_layout)
          in
          match d_space with
          | `Fragment fragment -> (
              let (* gh-ocannl-480 (cross-[k_o] accumulator residency): the accumulator fragment
                     array [fragment] was declared and loaded once by [mma_fragment_syntax]. Here
                     each [Tile_mma] at a serial [k_o] emits update-only mma steps into it -- no
                     per-[k_o] load or store of [d]. The trailing barrier keeps the next k-block's
                     cooperative staging from overwriting the shared tiles still being read. The
                     acceptance guard matches [mma_fragment_syntax]'s (both see the same
                     [lda]/[ldb]), so whenever the fragment scope accepts this branch does too. *)
                open
                PPrint
              in
              match combo with
              | Some (ab_typ, _acc_typ, _d_typ) when accepted () ->
                  let ptr_decl name typ ptr =
                    string (Printf.sprintf "%s *%s = reinterpret_cast<%s *>(" typ name typ)
                    ^^ ptr ^^ string ");"
                  in
                  let barrier = "__syncthreads();" in
                  let body_lines =
                    Hip_mma.k_loop_lines ~ab_typ ~acc:fragment ~ta ~tb ~lda ~ldb ~m ~n ~k
                    @ [ barrier ]
                  in
                  let body ~a_ptr ~b_ptr =
                    ptr_decl "__mma_ap" ("const " ^ ab_typ) a_ptr
                    ^^ hardline
                    ^^ ptr_decl "__mma_bp" ("const " ^ ab_typ) b_ptr
                    ^^ hardline
                    ^^ separate_map hardline string body_lines
                  in
                  Some
                    (fun ~a_ptr ~b_ptr ->
                      group
                        (string
                           (Printf.sprintf "{ /* tile_mma fragment update %dx%dx%d (rocwmma) */" m n
                              k)
                        ^^ nest 2 (hardline ^^ body ~a_ptr ~b_ptr)
                        ^^ hardline ^^ rbrace))
              | _ -> None)
          | `Device | `Shared | `Thread -> (
              match combo with
              | Some (ab_typ, acc_typ, d_typ) when accepted () ->
                  let open PPrint in
                  let mt = m / tile and nt = n / tile in
                  let frag = Hip_mma.frag_typ in
                  (* [reinterpret_cast] bridges the node's C element type to the rocWMMA fragment
                     type. *)
                  let ptr_decl name typ ptr =
                    string (Printf.sprintf "%s *%s = reinterpret_cast<%s *>(" typ name typ)
                    ^^ ptr ^^ string ");"
                  in
                  let barrier = "__syncthreads();" in
                  let body_lines =
                    [
                      barrier;
                      Printf.sprintf "%s __mma_acc[%d][%d];" (frag "accumulator" acc_typ None) mt nt;
                    ]
                    @ mma_d_boundary_lines ~dir:`Load ~acc_typ ~d_typ ~acc:"__mma_acc" ~ldd ~mt ~nt
                    @ Hip_mma.k_loop_lines ~ab_typ ~acc:"__mma_acc" ~ta ~tb ~lda ~ldb ~m ~n ~k
                    @ mma_d_boundary_lines ~dir:`Store ~acc_typ ~d_typ ~acc:"__mma_acc" ~ldd ~mt ~nt
                    @ [ barrier ]
                  in
                  let body ~a_ptr ~b_ptr =
                    ptr_decl "__mma_dp" d_typ d_ptr ^^ hardline
                    ^^ ptr_decl "__mma_ap" ("const " ^ ab_typ) a_ptr
                    ^^ hardline
                    ^^ ptr_decl "__mma_bp" ("const " ^ ab_typ) b_ptr
                    ^^ hardline
                    ^^ separate_map hardline string body_lines
                  in
                  Some
                    (fun ~a_ptr ~b_ptr ->
                      group
                        (string (Printf.sprintf "{ /* tile_mma %dx%dx%d (rocwmma) */" m n k)
                        ^^ nest 2 (hardline ^^ body ~a_ptr ~b_ptr)
                        ^^ hardline ^^ rbrace))
              | _ -> None))

    (* Cross-[k_o] accumulator residency (gh-ocannl-480): the marked local accumulator tile becomes
       a persistent rocWMMA accumulator-fragment array whose load/store bracket the whole serial
       reduction. Loaded once from [target] before the [k_o] loop, updated in place by the nested
       [Tile_mma]s (which see [`Fragment fragment] and take the update-only branch of [mma_syntax]),
       stored once after. Mirrors the Metal [simdgroup_matrix] rendering; the guard matches the
       [`Fragment] branch of [mma_syntax] so both accept together. *)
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
          let tile = Hip_mma.tile in
          match mma_combo ~a_prec ~b_prec ~d_prec with
          | Some (_ab_typ, acc_typ, d_typ)
            when (match d_space with `Fragment _ -> false | `Device | `Shared | `Thread -> true)
                 && rocwmma_accepts ~a_prec ~b_prec ~d_prec ~m ~n ~k
                      ~d:(rocwmma_d ~ldd d_space d_layout) ~a:(lda, a_space, a_layout)
                      ~b:(ldb, b_space, b_layout) ->
              let open PPrint in
              let mt = m / tile and nt = n / tile in
              let frag = Hip_mma.frag_typ in
              let ptr_decl name typ ptr =
                string (Printf.sprintf "%s *%s = reinterpret_cast<%s *>(" typ name typ)
                ^^ ptr ^^ string ");"
              in
              let barrier = "__syncthreads();" in
              let lines_before =
                [
                  barrier;
                  Printf.sprintf "%s %s[%d][%d];" (frag "accumulator" acc_typ None) fragment mt nt;
                ]
                @ mma_d_boundary_lines ~dir:`Load ~acc_typ ~d_typ ~acc:fragment ~ldd ~mt ~nt
                @ [ "/* rocwmma fragment reduction body begins */" ]
              in
              let lines_after =
                "/* rocwmma fragment reduction body ends */"
                :: mma_d_boundary_lines ~dir:`Store ~acc_typ ~d_typ ~acc:fragment ~ldd ~mt ~nt
                @ [ barrier ]
              in
              let d_decl = ptr_decl "__mma_dp" d_typ d_ptr in
              Some
                (group
                   (string (Printf.sprintf "{ /* rocwmma fragment %dx%d across k_o */" m n)
                   ^^ nest 2
                        (hardline ^^ d_decl ^^ hardline
                        ^^ separate_map hardline string lines_before
                        ^^ hardline ^^ body () ^^ hardline
                        ^^ separate_map hardline string lines_after)
                   ^^ hardline ^^ rbrace))
          | _ -> None)
  end

  let backend_facts = Backend_intf.hip_facts

  let codegen_capabilities () =
    let module Config = Hip_syntax_config (struct
      let procs = [||]
    end) in
    C_syntax.codegen_capabilities (module Config)

  (* Non-tensorized kernels use [Cuda_like_config.Hip.header_prelude] alone. For the tensorized leg,
     the alias makes [hiprtc_options] choose the rocWMMA include path and language mode
     (gh-ocannl-1338). *)
  let probe_prelude ~with_rocwmma =
    if with_rocwmma then
      String.concat ~sep:"\n" (List.map Cuda_like_config.Hip.conditional_includes ~f:snd)
      ^ "\nusing ocannl_probe_rocwmma_t = rocwmma::float16_t;\n"
      ^ Cuda_like_config.Hip.header_prelude
    else Cuda_like_config.Hip.header_prelude

  let routine_name_probe ~with_rocwmma () =
    let module Syntax = C_syntax.C_syntax (Hip_syntax_config (struct
      let procs = [||]
    end))
    in
    let compile source =
      match hip_to_code ~name:"vendor_idents_probe" source with
      | _ -> Ok ()
      | exception Hiprtc.Hiprtc_error { message; _ } -> Error message
    in
    Syntax.routine_name_probe ~prelude:(probe_prelude ~with_rocwmma) ~compile

  (* gh-ocannl-1026: the header files hiprtc reads for a kernel, as the compiler itself resolved
     them, digested by content: SDK and rocWMMA headers are upgraded in place, independently of the
     runtime and hiprtc versions. The probe compiles the prelude kernels compile under with the
     options [hip_to_code] passes for it, so the files are the ones the include search order selects
     for real kernels: a scalar kernel's, or with [~with_rocwmma] a tensorized one's, whose rocWMMA
     include path can shadow a scalar kernel's header. [target_archs] is the device set as the
     guarded half recorded it, so the probe makes no driver query (gh-ocannl-2561).

     Asked again at every lookup, for every architecture in the set: only the compiler can say what
     a compile would read now -- a header installed anywhere on the search path, under any
     timestamp, or newly found by a [__has_include] -- and a kernel compiles for whichever device is
     current, whose predefined macros can select headers. Each lookup thus costs a compile per
     architecture, outside the device-init deadline. The union of what the successful ones read is
     digested, and the architectures whose dependency list hiprtc could not give are returned beside
     it: comgr's compilation cache does that unless [AMD_COMGR_CACHE=0] (the backend leaves the
     environment as it found it), as does a missing hiprtc or a header one target rejects. [Some (0,
     _)] is a compile that read no header from disk.

     Each completed lookup starts a new generation of the kernel code cache ([header_epoch], in its
     keys): code reused under an identity was compiled after that identity's lookup, so against the
     headers it observed, however they changed before. A timing search looks its identity up before
     compiling candidates, which still share each other's code. *)
  let header_epoch = Atomic.make 0

  let observed_headers =
    let lock = Stdlib.Mutex.create () in
    fun ~with_rocwmma ~target_archs ->
      Stdlib.Mutex.protect lock (fun () ->
          let hip_src =
            probe_prelude ~with_rocwmma
            ^ "\nextern \"C\" __global__ void ocannl_header_probe() {}\n"
          in
          let options =
            hiprtc_options ~target_archs
              ~extra_options:(Cuda_like_config.hip_extra_compile_options ())
              hip_src
          in
          let hip_src = with_conditional_includes hip_src in
          let read_by arch =
            record_comgr_env_once ();
            warn_if_hip_path_shadowed ();
            match
              Hiprtc.compile_to_code_with_includes ~hip_src ~name:"ocannl_header_probe.hip"
                ~options:(("--offload-arch=" ^ arch) :: options)
                ~with_debug:false
            with
            | code -> Hiprtc.included_files code
            | exception (Hiprtc.Hiprtc_error _ | Hiprtc.Library_not_found _) -> None
          in
          (* Each architecture is digested at its own read and contributes on its own; one whose
             compile or files cannot be read is named unavailable. The successful per-target digests
             are combined in architecture order, with no second read of the files. *)
          let read, unavailable =
            List.partition_map (List.dedup_and_sort target_archs ~compare:String.compare)
              ~f:(fun arch ->
                match
                  Option.bind (read_by arch) ~f:(fun files ->
                      Option.map (Utils.files_content_digest files) ~f:(fun digest ->
                          (files, digest)))
                with
                | Some (files, digest) -> First (arch, files, digest)
                | None -> Second arch)
          in
          let observed =
            if List.is_empty read then None
            else
              let files =
                List.dedup_and_sort
                  (List.concat_map read ~f:(fun (_, files, _) -> files))
                  ~compare:String.compare
              in
              Some
                ( List.length files,
                  Stdlib.Digest.to_hex
                    (Stdlib.Digest.string
                       (String.concat
                          (List.map read ~f:(fun (arch, _, digest) -> arch ^ "\000" ^ digest ^ "\n"))))
                )
          in
          (observed, unavailable))

  module Compile = C_syntax.Compile_driver (Hip_syntax_config)

  let next_program_id = Atomic.make 0
  let new_program code = { program_id = Atomic.fetch_and_add next_program_id 1; code }

  (* {2 The kernel code cache (gh-ocannl-1314)}

     hiprtc's cost is mostly per PROGRAM, and it compiles one program at a time per process:
     measured on the dumped 261-kernel source of a [gpt2_mini_train] step, one joint program took
     5.3 s on gfx1102 (3.0 s on gfx1151), the same kernels as one program each 87.7 s (37.1 s), and
     threads changed neither, however many. A search candidate re-renders the whole routine and
     typically changes a handful of its kernels, so the batch path compiles only the kernels no
     earlier compile in this process produced -- its cache misses -- as ONE program, and reuses the
     rest.

     A kernel's key is its canonical standalone source ([render_batch]'s [key_text i]: the includes
     and the builtins it uses verbatim, its definition with the names it owns -- loop and
     static-index symbols, scope locals, its nodes' identifiers, the emitter's derivations of them
     -- renamed by first occurrence and its segment index dropped,
     [Kernel_code_cache.canonical_kernel], gh-ocannl-1525), and the complete hiprtc option list its
     standalone source compiles under ([hiprtc_options]: the device set's target architectures, the
     include paths, the numerics flags, the debug flag). Misses with different option lists compile
     as separate programs, so a kernel's code always came from its own option list; misses with
     equal keys compile once ([Kernel_code_cache.resolve]). The reused code was compiled from the
     same kernel text up to that renaming -- a bijection on names the kernel binds, which an emitted
     kernel's meaning and its machine code do not depend on -- possibly beside other kernels and
     possibly under another name: the builtins are [__forceinline__] helpers and read-only
     constants, so a companion changes nothing it computes, and the function is looked up by the
     symbol the cache stored with it ([code.symbol]), while diagnostics keep the kernel's current
     name. Process-local and bounded by [hip_kernel_cache_mib]; 0 disables it, and every batch
     compiles as one program of all its kernels, as before. Parameters, bindings and launch geometry
     always come from the current rendering, and every kernel still goes through [link_proc]'s
     checks. *)
  let kernel_cache_capacity_bytes =
    lazy
      (Kernel_code_cache.check_capacity_mib ~key:"hip_kernel_cache_mib"
         (Utils.registered_int ~arg_name:"hip_kernel_cache_mib")
      * 1024 * 1024)

  let kernel_cache : (program * string) Kernel_code_cache.t =
    Kernel_code_cache.create ~capacity_bytes:(fun () -> Lazy.force kernel_cache_capacity_bytes)

  (* Held from the cache lookups to the publication of what they missed, so two domains compiling
     the same kernels cannot both miss and both compile them: the second finds the first's code.
     hiprtc compiles one program at a time per process anyway, so serializing here costs nothing it
     was not already paying. *)
  let kernel_compile_lock = Stdlib.Mutex.create ()

  let compile_kernels ~batch ~names bindings lowereds =
    Compile_cost.record_reuse_capable ();
    let r =
      Compile.render_batch ~names bindings lowereds ~includes:Cuda_like_config.Hip.header_prelude
        ~builtins:Builtins_hip.builtins
        ~conditional_includes:Cuda_like_config.Hip.conditional_includes ()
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
    ensure_initialized ();
    let target_archs = hiprtc_target_archs () in
    let extra_options = Cuda_like_config.hip_extra_compile_options () in
    (* The routine's full source, as codegen emitted it, is its [.hip] artifact whatever was
       compiled: the debug view of what codegen emitted (and what tests read) does not depend on
       what the cache held. The renaming is the key's alone; hiprtc compiles the emitted text. *)
    let full_source = r.assemble all in
    write_source_artifact ~name (with_conditional_includes full_source);
    (* Not under device debugging: a code object's debug info then names the source file it was
       compiled from, which a later compile of the same routine rewrites, so reuse would point a
       debugger at text that is not the code's. Every kernel compiles, as with the cache off. *)
    let enabled = Kernel_code_cache.enabled kernel_cache && not (Utils.with_runtime_debug ()) in
    (* Clears what an earlier compile of this name left, which is not this compile's; with
       [log_header], writes the [.hip_log] an all-hit compile has no hiprtc call to write. *)
    let clear_artifacts ?log_header () =
      if Utils.settings.output_debug_files_in_build_directory then (
        let dir = Stdlib.Filename.dirname (Utils.routine_artifact_path ~extension:".hsaco" name) in
        let part_prefix = Utils.routine_artifact_name ~suffix:".part" ~extension:"" name in
        let ours file =
          List.exists [ ".hsaco"; ".hip_log" ] ~f:(fun extension ->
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
              (Utils.routine_artifact_path ~extension:".hip_log" name)
              ~data))
    in
    let log_header n_compiled =
      Printf.sprintf "/* kernel code cache: compiled %d of %d kernels, reused %d */\n" n_compiled n
        (n - n_compiled)
    in
    (* One program of [idxs]. A program of every kernel in batch order is the routine's own source,
       already written as [<name>.hip]; any other program is written as [<name>.part<k>.hip] beside
       its code object and log, under the name hiprtc was given, so its diagnostics and debug info
       point at the text it compiled. [.part<k>] is a spelling no routine name takes. *)
    let compile_group ~log_header ~group ~n_groups options idxs =
      let whole = n_groups = 1 && List.equal Int.equal idxs all in
      let suffix = if whole then "" else ".part" ^ Int.to_string group in
      let source = with_conditional_includes (r.assemble idxs) in
      if not whole then write_source_artifact ~suffix ~name source;
      (* Before the call: a program hiprtc refuses was still given these kernels. *)
      Compile_cost.record_kernels ~rendered:0 ~compiled:(List.length idxs);
      let code =
        try
          Compile_cost.time_device (fun () ->
              compile_program ~suffix ~name ~log_header ~options source)
        with exn ->
          let backtrace = Stdlib.Printexc.get_raw_backtrace () in
          let exn =
            Option.value (diagnose_compile_options ~options ~extra_options exn) ~default:exn
          in
          r.attribute idxs exn backtrace
      in
      (new_program code, code.Hiprtc.code_length)
    in
    if not enabled then
      (* As before the cache: one program of every kernel, each looked up by its own name. *)
      let log_header = log_header n in
      Stdlib.Mutex.protect kernel_compile_lock (fun () ->
          clear_artifacts ();
          let program, _ =
            compile_group ~log_header ~group:0 ~n_groups:1
              (hiprtc_options ~target_archs ~extra_options full_source)
              all
          in
          (Array.map kernel_names ~f:(fun symbol -> (program, symbol)), r.entries))
    else
      (* Each kernel keyed by its canonical standalone source ([render_batch]'s [key_text]: the
         names it owns renamed, its segment index dropped, gh-ocannl-1525) plus the complete hiprtc
         option list its standalone source compiles under. *)
      let options =
        Array.init n ~f:(fun i -> hiprtc_options ~target_archs ~extra_options (r.assemble [ i ]))
      in
      let keys =
        (* [header_epoch]: code compiled before the latest timing-identity lookup is not reused
           after it. Absent until a process's first lookup, so its keys are otherwise as before. *)
        let epoch =
          match Atomic.get header_epoch with
          | 0 -> []
          | epoch -> [ "header_epoch=" ^ Int.to_string epoch ]
        in
        Array.init n ~f:(fun i ->
            Kernel_code_cache.key ~parts:(options.(i) @ [ r.key_text i ] @ epoch))
      in
      let header = ref "" in
      let resolved =
        Kernel_code_cache.resolve kernel_cache ~lock:kernel_compile_lock ~keys ~options
          ~symbols:kernel_names ~always_lock:Utils.settings.output_debug_files_in_build_directory
          ~before_compile:(fun ~n_compiled ~n_groups ->
            header := log_header n_compiled;
            clear_artifacts ?log_header:(if n_groups = 0 then Some !header else None) ())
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

  (* {2 Post-link scratch validation (gh-ocannl-533)}

     A kernel's private (scratch) segment is sized by the compiler and budgeted by the runtime only
     at dispatch. When the dispatch asks for more scratch than the device can back, ROCm aborts the
     QUEUE -- "[UpdateScratch] scratch_size overflow!" / [HSA_STATUS_ERROR_INVALID_ARGUMENT] -- and
     what reaches OCaml out of synchronize is a bare [hipErrorInvalidValue], the same code an
     uninitialized input yields. There is nothing to classify on, and the stream is already dead:
     gh-ocannl-533 saw one autotune candidate take the whole benchmark process down with it.

     So this is prediction, not recovery (see archive/docs/proposals/gh-ocannl-536.md): read the
     linked kernel's private segment size and decline an over-budget kernel BEFORE it is ever
     launched, as a typed [Resource_exceeded Thread_scratch]. To a tuner candidate that is an
     ordinary decline the blocker census tabulates; a hand-written schedule gets the usual
     [Utils.User_error] rendering at the public [Context.compile] boundary.

     The budget model, established experimentally on gfx1151 (Radeon 8060S, ROCm 7.14, WSL2) -- see
     the gh-ocannl-533 writeup:

     - The rejection is a function of the per-work-item size ALONE. A kernel at 98320 B/work-item
     launches at 204800 work-items; one at 114704 B is rejected at a SINGLE work-item. So the
     runtime backs the worst-case fully-occupied device, not the requested grid, and the check needs
     no launch geometry. - The cutoff sits where [private_seg_size] rounded up to a 64-byte granule,
     times the device's maximum resident work-items ([max_threads_per_multiprocessor *
     multiprocessor_count]), crosses 4 GiB. Measured boundary: 104832 B accepted, 104848 B rejected;
     the model reproduces every one of the ~70 sampled points, including both sides of that 16-byte
     step. - The compiler separately refuses a stack frame over 262136 B, so it never emits a kernel
     far above this; #533's 163856 B is comfortably inside what compiles and outside what launches.

     The 4 GiB cap is not a value any HIP or HSA query exposes -- the abort comes from the WSL WDDM
     thunk ([wsl::thunk::ComputeQueue::UpdateScratch]) -- so it is a documented constant from this
     experiment, while the multiplier is genuinely queried. Where the model is unverified the right
     answer is silence, not a guess: [ocannl_hip_scratch_validation=false] disables the check
     entirely, and a device that reports no usable occupancy figures is never rejected. *)

  let hip_scratch_validation =
    lazy (Utils.get_global_flag ~default:true ~arg_name:"hip_scratch_validation")

  (* The compile-side half (gh-ocannl-1313): LLVM AMDGPU refuses a kernel whose stack frame exceeds
     this many bytes, and hiprtc reports it only after compiling the whole kernel, as an untyped
     [HIPRTC_ERROR_COMPILATION] — "stack frame size (360544) exceeds limit (262136)", measured on
     gfx1102 after 52 s; gh-ocannl-533 saw the same limit on gfx1151. Published as
     [hardware_limits.max_thread_private_bytes], so [Schedule.check_hardware_limits_classified]
     declines such a kernel from its declared [Local] scratch before codegen. A compiler limit, not
     a budget model like the post-link check below, so [hip_scratch_validation] does not lift it:
     past it there is no kernel to validate.

     What is compared is the DECLARED arrays, and the frame holds more than them: 92 bytes more on
     that kernel, and a kernel that spills registers puts its spill slots there too. So the
     published budget keeps a reserve below the compiler's limit, for the same reason
     [hip_scratch_budget]'s near-limit fixture sizes itself about 2 KB under it: a kernel whose
     arrays land just under 262136 bytes would otherwise pass the gate and still die in hiprtc,
     untyped (Codex P1 on PR #1115). A kernel whose non-array frame exceeds the reserve can still
     reach that failure; the reserve narrows the band, it cannot close it before codegen. *)
  let compiler_frame_limit_bytes = 262136
  let frame_reserve_bytes = 1024

  (* Total scratch the runtime backs = per-work-item size, rounded up to the allocation granule,
     times the device's maximum resident work-items. *)
  let scratch_granule_bytes = 64
  let scratch_total_cap_bytes = 4 * 1024 * 1024 * 1024

  let scratch_limit_per_work_item (attrs : H.Device.attributes) =
    let resident = attrs.max_threads_per_multiprocessor * attrs.multiprocessor_count in
    if resident <= 0 then None
    else
      (* Largest granule-aligned size whose full-occupancy total still fits the cap. *)
      let granules_per_work_item = scratch_total_cap_bytes / resident / scratch_granule_bytes in
      if granules_per_work_item <= 0 then None
      else Some (granules_per_work_item * scratch_granule_bytes)

  let scratch_budget_of_device (device : device) =
    let attrs = device_attributes ~ordinal:device.ordinal device.dev.dev in
    (attrs, scratch_limit_per_work_item attrs)

  (* Single source of truth for the enforced post-link scratch limit of [device] (gh-ocannl-2404):
     both [thread_scratch_limit] and [validate_scratch_budget] read from here, so callers checking
     whether a fixture is over budget move with [scratch_limit_per_work_item] and
     [hip_scratch_validation] rather than restating them. *)
  let enforced_scratch_budget (device : device) =
    if Lazy.force hip_scratch_validation then
      let attrs, limit = scratch_budget_of_device device in
      Option.map limit ~f:(fun limit -> (attrs, limit))
    else None

  let thread_scratch_limit (device : device) = Option.map (enforced_scratch_budget device) ~f:snd

  let validate_scratch_budget ~(device : device) ~name func =
    Option.iter (enforced_scratch_budget device) ~f:(fun (attrs, limit) ->
        let requested =
          H.Module.get_function_attribute func H.Module.HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        in
        let rounded =
          (requested + scratch_granule_bytes - 1) / scratch_granule_bytes * scratch_granule_bytes
        in
        if rounded > limit then
          raise
          @@ Schedule_outcome.Cause_at
               ( Schedule_outcome.Backend_link,
                 Schedule_outcome.Resource_exceeded
                   {
                     resource = Schedule_outcome.Thread_scratch;
                     requested;
                     limit = Some limit;
                     detail =
                       [%string
                         "HIP: kernel %{name} needs %{requested#Int} bytes of private (scratch) \
                          memory per work-item, above the %{limit#Int} bytes this device can back \
                          at full occupancy (%{attrs.max_threads_per_multiprocessor#Int} \
                          work-items x %{attrs.multiprocessor_count#Int} CUs against a \
                          %{scratch_total_cap_bytes#Int}-byte scratch allocation). Launching it \
                          would abort the queue rather than fail cleanly (gh-ocannl-533)"];
                   } ))

  (* gh-ocannl-1872: the HIP twin of the CUDA launch's back-off (gh-ocannl-1773). A launch, a
     graph's instantiation or a graph launch the runtime refuses with [HIP_ERROR_OUT_OF_MEMORY] was
     refused before anything ran, and under a concurrent GPU batch it can succeed once a neighbour
     releases memory, so it is retried over the same pauses; on give-up the runtime's own exception
     is re-raised unchanged, which is what the sweep's serial-rerun table keys on ([tools/sweep.sh]
     [ENVIRONMENT_REFUSALS]). There is no hopeless shortcut and no reservation reset here: HIP's
     scratch is budgeted per work-item and over-budget frames are declined at link
     ([validate_scratch_budget]), and [hipLimitStackSize] does not govern scratch. The stderr line
     states the kernel's private segment for the record. *)
  let launch_memory_backoff_seconds = [ 0.5; 1.; 2.; 4.; 8. ]
  let launch_memory_retries = Atomic.make 0
  let launch_memory_refusals = Atomic.make 0
  let graph_launch_memory_drops = Atomic.make 0

  let is_out_of_memory = function
    | H.Hip_error { status; _ } -> (
        match H.sexp_of_result status with
        | Sexp.Atom "HIP_ERROR_OUT_OF_MEMORY" -> true
        | _ -> false)
    | Resource_fault_injection.Simulated_launch_oom _ -> true
    | _ -> false

  (* While [sequence_segments] stream-captures a routine's segments, kernel launches are only
     recorded: they must not sleep through a back-off mid-capture. The graph launch backs off for
     them. *)
  let capturing : bool Stdlib.Domain.DLS.key = Stdlib.Domain.DLS.new_key (fun () -> false)

  let launch_with_memory_backoff ?(verb = "launching") ~name ~(scratch : string Lazy.t) launch =
    let artifact = Resource_fault_injection.Routine { name } in
    let rec attempt pauses =
      try
        Resource_fault_injection.hit ~artifact Gpu_launch_before_submit;
        launch ()
      with exn when is_out_of_memory exn ->
        let backtrace = Stdlib.Printexc.get_raw_backtrace () in
        let free, total =
          try
            Resource_fault_injection.hit ~artifact Gpu_launch_backoff_before_mem_query;
            H.Device.get_free_and_total_mem ()
          with H.Hip_error _ -> (-1, -1)
        in
        let give_up = List.is_empty pauses in
        Stdio.eprintf
          "hip: %s %s was refused device memory (HIP_ERROR_OUT_OF_MEMORY): %s, with %d of %d B \
           free; %s (gh-ocannl-1872)\n\
           %!"
          verb name (Lazy.force scratch) free total
          (if give_up then "giving up after the back-off"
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

  let link_proc ~prior_context ~name ~symbol ~(kparams : (string * kparam_source) list)
      ~(launch : Low_level.launch_dims) ~ctx_buffers lowered_bindings run_module =
    let func = H.Module.get_function run_module ~name:symbol in
    let device = prior_context.device in
    validate_scratch_budget ~device ~name func;
    (* gh-ocannl-1530: the compiled kernel's static shared bytes, for the routine's census. *)
    Compiled_kernels.record ~kernel:symbol
      ~static_workgroup_bytes:
        (H.Module.get_function_attribute func H.Module.HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES);
    let stream_name = get_name device in
    (* Pre-resolve slab bases to keep the owning [Deviceptr.t]'s alive for the lifetime of the task
       closure; region views ([Tensor_at]) are non-owning and must not outlive the slab base. *)
    let ctx_bases = Map.map ctx_buffers ~f:(Slab.resolve_pool device) in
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
      let module S = H.Stream in
      let args : S.kernel_param list =
        (* TODO: should we prohibit or warn about local-only tensors that are in
           prior_context.ctx_buffers? *)
        List.map kparams ~f:(function
          | _name, Kparam_ptr tn ->
              let loc = Option.value_exn ~here:[%here] @@ Map.find ctx_buffers tn in
              let base = Map.find_exn ctx_bases tn in
              S.Tensor_at (H.Deviceptr.offset base ~bytes:loc.offset)
          | _name, Log_file_name -> S.Int log_id
          | _name, Merge_buffer ->
              let loc = Option.value_exn ~here:[%here] !(device.merge_buffer) in
              let base = Slab.resolve_pool device loc in
              S.Tensor_at (H.Deviceptr.offset base ~bytes:loc.offset)
          | _name, Static_idx s ->
              let i = Indexing.find_exn lowered_bindings s in
              (* Shared bind-time validation: negativity, range -- inclusive [0, range] for symbolic
                 extents (gh-490), strict [0, range) for indices -- and index width. *)
              Indexing.validate_bound_value ~width64:Utils.settings.large_models s !i;
              S.Int !i
          | _name, Kparam_serial_scratch _ -> invalid_arg "Hip_backend.link: CUDA scratch parameter"
          | _name, (Kparam_pool_slab _ | Kparam_pool_slots _) ->
              Backend_intf.unexpected_pooled_kparam ~backend:"Hip_backend")
      in
      set_ctx @@ ctx_of prior_context;
      [%log "launching the kernel"];
      (* Launch dimensions derived from hardware-annotated loops (axis-types proposal §4);
         all-Serial kernels launch 1x1x1, as before. Static [__shared__] declarations do not use the
         dynamic pool, so [shared_mem_bytes] stays 0. *)
      let submit () =
        S.launch_kernel func ~grid_dim_x:launch.Low_level.grid.(0)
          ~grid_dim_y:launch.Low_level.grid.(1) ~grid_dim_z:launch.Low_level.grid.(2)
          ~block_dim_x:launch.Low_level.block.(0) ~block_dim_y:launch.Low_level.block.(1)
          ~block_dim_z:launch.Low_level.block.(2) ~shared_mem_bytes:0 device.runner args
      in
      let launch_kernel () =
        if Stdlib.Domain.DLS.get capturing then submit ()
        else
          launch_with_memory_backoff ~name
            ~scratch:
              (lazy
                (let attrs, _ = scratch_budget_of_device device in
                 let per_item =
                   H.Module.get_function_attribute func H.Module.HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
                 in
                 let resident = attrs.max_threads_per_multiprocessor * attrs.multiprocessor_count in
                 Printf.sprintf
                   "its private segment is %d B per work-item x %d resident work-items = %d B"
                   per_item resident (per_item * resident)))
            submit
      in
      if Utils.debug_log_from_routines () then
        (* The routine's log lines are device-side [printf]: under [debug_log_to_stream_files] the
           window keeps them off stdout even when no caller opened one, draining the device before
           it closes (the debug-only synchronization [await] uses, gh-ocannl-1636). *)
        Utils.routine_log_window
          ~drain:(fun () -> H.Context.synchronize ())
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
    set_ctx ctx;
    let run_module = load_module ~options:(run_options ()) code.code.code in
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
    set_ctx ctx;
    (* Each distinct program is loaded once, its module shared by the kernels it holds; every task
       keeps its own kernel's module alive through its [context_lifetime], as before. *)
    let modules = Hashtbl.create (module Int) in
    let module_of (program : program) =
      Hashtbl.find_or_add modules program.program_id ~default:(fun () ->
          let run_module = load_module ~options:(run_options ()) program.code in
          run_module)
    in
    let count = Array.length code_batch.kparams_and_names in
    let procs =
      Array.mapi code_batch.kparams_and_names ~f:(fun i (kparams, name, launch) ->
          Resource_fault_injection.hit
            ~artifact:(Routine_segment { routine = name; index = i; count })
            Link_batch_before_segment;
          let program, symbol = code_batch.programs.(i) in
          link_proc ~prior_context ~name ~symbol ~kparams ~launch ~ctx_buffers lowered_bindings
            (module_of program))
    in
    (lowered_bindings, procs)

  (* One HIP graph for a fissioned routine's whole segment batch (gh-ocannl-488), mirroring the CUDA
     backend: stream-capture the segment launch loop once per distinct set of launch-time-varying
     arguments — static-index binding values, plus the merge-buffer position when the routine reads
     it — instantiate, and replay with a single hipGraphLaunch per step instead of one launch per
     segment. Baking kernel arguments into the graph is sound because context buffer bases are
     pre-resolved at link time (tnode pools are never reallocated in place while their routines are
     live; the merge pool, which can be, is part of the key by pointer identity) and every other
     varying argument is part of the key. Instantiated graphs are retained in a bounded FIFO cache,
     so a training loop cycling through batch-index bindings replays cached graphs from the second
     epoch on. Transparent fallback to per-segment launches: when kernel logging is on (the log id
     is a fresh kernel argument every run), when disabled via [gpu_graph_capture=false], or
     permanently for this routine if the runtime rejects capture. *)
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
      let current_key () =
        let idx = List.map bindings ~f:(fun (_, r) -> Int.to_string !r) in
        let merge =
          if not uses_merge_buffer then []
          else
            match !(device.merge_buffer) with
            | Some loc ->
                [ H.Deviceptr.string_of (Slab.resolve_pool device loc); Int.to_string loc.offset ]
            | None -> [ "no-merge" ]
        in
        String.concat ~sep:";" (idx @ merge)
      in
      let drop_exec_and_run_plain ~key ~message exec =
        Atomic.incr graph_launch_memory_drops;
        Stdio.eprintf
          "hip: launching the graph of %s was refused device memory (%s): dropping its exec and \
           running its segments plainly this time (gh-ocannl-1872)\n\
           %!"
          name message;
        Hashtbl.remove cache key;
        Queue.filter_inplace order ~f:(fun k -> not (String.equal k key));
        H.Stream.synchronize device.runner;
        H.Graph.exec_destroy exec;
        Atomic.incr graph_execs_destroyed;
        run_plain ()
      in
      (* A graph launch refused device memory is never retried on its exec: on CUDA such a retry was
         accepted with the memory still held and the replay then faulted (gh-ocannl-1872), and HIP
         is held to the same shape. The exec is dropped and destroyed, the segments run plainly this
         time, where each kernel launch backs off, and the next run captures afresh. Called under
         [graphs.lock]. *)
      let launch_graph ~key exec =
        let artifact =
          Resource_fault_injection.Graph_capture
            { device_id = device.device_id; routine = name; key = Some key }
        in
        match
          Resource_fault_injection.hit ~artifact Graph_capture_replay;
          H.Graph.launch exec device.runner
        with
        | () -> ()
        | exception (H.Hip_error { message; _ } as exn) when is_out_of_memory exn ->
            drop_exec_and_run_plain ~key ~message exec
        | exception Resource_fault_injection.Simulated_graph_replay_oom message ->
            drop_exec_and_run_plain ~key ~message exec
      in
      let capture ~key () =
        let artifact =
          Resource_fault_injection.Graph_capture
            { device_id = device.device_id; routine = name; key = Some key }
        in
        (* RELAXED, not THREAD_LOCAL: GC finalizers (module unloads, buffer frees of dead handles)
           can fire at any allocation point on the capturing thread, and stricter modes make the
           runtime reject such "potentially unsafe" calls mid-capture — with the exception then
           escaping [Gc.finalise] at an arbitrary program point. The finalizers only release dead
           handles, so they are genuinely safe to run concurrently with capture. *)
        Resource_fault_injection.hit ~artifact Graph_capture_begin;
        H.Graph.begin_capture ~mode:H.Graph.RELAXED device.runner;
        let graph =
          try
            let prior = Stdlib.Domain.DLS.get capturing in
            Stdlib.Domain.DLS.set capturing true;
            Exn.protect
              ~f:(fun () ->
                Resource_fault_injection.hit ~artifact Graph_capture_launch;
                run_plain ())
              ~finally:(fun () -> Stdlib.Domain.DLS.set capturing prior);
            Resource_fault_injection.hit ~artifact Graph_capture_end;
            H.Graph.end_capture device.runner
          with exn ->
            (* Terminate the capture before propagating, else the stream stays in capture mode. *)
            (try H.Graph.destroy (H.Graph.end_capture device.runner) with H.Hip_error _ -> ());
            raise exn
        in
        (* Instantiation gets the launches' back-off too: on CUDA it is where a graph's kernels
           first reserve their local memory (gh-ocannl-1872), and HIP is held to the same shape. *)
        Exn.protect
          ~f:(fun () ->
            Resource_fault_injection.hit ~artifact Graph_capture_instantiate;
            launch_with_memory_backoff ~verb:"instantiating" ~name:("the graph of " ^ name)
              ~scratch:(lazy (Printf.sprintf "a graph of %d kernels" (List.length tasks)))
              (fun () ->
                let exec = H.Graph.instantiate graph in
                (* gh-ocannl-3073: count and register the instantiated exec immediately, before
                   [H.Graph.destroy graph] in [finally] can raise (e.g. [Sys.Break]), so an
                   interrupted template destroy cannot orphan the exec outside
                   [device.dev.graph_execs]. *)
                Atomic.incr graph_execs_created;
                Backend_impl.Weak_registry.register device.dev.graph_execs exec;
                exec))
          ~finally:(fun () -> H.Graph.destroy graph)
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
                                if Queue.length order >= max_cached_graphs then (
                                  let victim = Queue.dequeue_exn order in
                                  (* The evicted exec may still have a pending launch on the
                                     stream. *)
                                  H.Stream.synchronize device.runner;
                                  H.Graph.exec_destroy (Hashtbl.find_exn cache victim);
                                  Atomic.incr graph_execs_destroyed;
                                  Hashtbl.remove cache victim);
                                Hashtbl.set cache ~key ~data:exec;
                                Queue.enqueue order key;
                                launch_graph ~key exec
                            | exception (H.Hip_error { message; _ } as exn)
                              when is_out_of_memory exn ->
                                (* Refused device memory after the back-off, which says nothing
                                   about capture: run the segments plainly this time, where a
                                   lasting refusal surfaces as the kernel launch's own, and capture
                                   again on the next run (gh-ocannl-1872). *)
                                Stdio.eprintf
                                  "ocannl: the HIP graph of routine %s was refused device memory \
                                   (%s); running its segments plainly this time\n\
                                   %!"
                                  name message;
                                run_plain ()
                            | exception
                                ((Resource_fault_injection.Simulated_capture_error _ | H.Hip_error _)
                                 as exn) ->
                                (* E.g. capture unsupported on this runtime: fall back to
                                   per-segment launches for this routine (same-stream FIFO supplies
                                   the segment ordering), and re-run outside capture so a genuine
                                   launch failure surfaces on the plain path. Both real driver
                                   errors and simulated fault-injection errors flow through this
                                   single handler. *)
                                let reason =
                                  match exn with
                                  | Resource_fault_injection.Simulated_capture_error msg -> msg
                                  | H.Hip_error { status; message } ->
                                      Printf.sprintf "%s: %s" message
                                        (Sexp.to_string_hum @@ H.sexp_of_result status)
                                  | _ -> assert false
                                in
                                broken := true;
                                Stdio.eprintf
                                  "ocannl: disabling HIP graph capture for routine %s (%s)\n%!" name
                                  reason;
                                run_plain ())));
            },
          fun () -> destroy_graphs graphs )

  let get_global_debug_info () =
    Sexp.message "hip_global_debug"
      [
        ("live_streams", [%sexp_of: int] @@ H.Stream.get_total_live_streams ());
        ("live_graph_execs", [%sexp_of: int] @@ live_graph_execs ());
        ("graph_execs_created", [%sexp_of: int] @@ Atomic.get graph_execs_created);
        ("graph_execs_destroyed", [%sexp_of: int] @@ Atomic.get graph_execs_destroyed);
        ("events_recorded", [%sexp_of: int] @@ Atomic.get events_recorded);
        (* gh-ocannl-1872: launches refused device memory, retried and given up on. *)
        ("launch_memory_retries", [%sexp_of: int] @@ Atomic.get launch_memory_retries);
        ("launch_memory_refusals", [%sexp_of: int] @@ Atomic.get launch_memory_refusals);
        ("graph_launch_memory_drops", [%sexp_of: int] @@ Atomic.get graph_launch_memory_drops);
      ]

  let static_properties () =
    let device_properties =
      Array.init (num_devices ()) ~f:(fun ordinal ->
          let dev = H.Device.get ~ordinal in
          let attributes = H.Device.get_attributes dev in
          let props =
            [
              ("device_name", Sexp.Atom attributes.name);
              ("device_ordinal", [%sexp_of: int] ordinal);
              ("gcn_arch_name", Sexp.Atom attributes.gcn_arch_name);
              ("multiprocessor_count", [%sexp_of: int] attributes.multiprocessor_count);
              ("clock_rate", [%sexp_of: int] attributes.clock_rate);
              ("warp_size", [%sexp_of: int] attributes.warp_size);
              ("async_engine_count", [%sexp_of: int] attributes.async_engine_count);
              ("compute_capability_major", [%sexp_of: int] attributes.compute_capability_major);
              ("compute_capability_minor", [%sexp_of: int] attributes.compute_capability_minor);
              ("max_threads_per_block", [%sexp_of: int] attributes.max_threads_per_block);
              (* The launch-dimension limits the schedule layer gates against: [max_grid_size] feeds
                 [hardware_limits.max_grid_yz], and [max_threads_dim] bounds a workgroup
                 per-dimension (beyond the [max_threads_per_block] product). Surfaced so a run on
                 hardware can read back what the gates compare against -- otherwise the only
                 evidence a query is not degenerate is that nothing got rejected. *)
              ("max_grid_size", [%sexp_of: int * int * int] attributes.max_grid_size);
              ("max_threads_dim", [%sexp_of: int * int * int] attributes.max_threads_dim);
              ("unified_addressing", [%sexp_of: bool] attributes.unified_addressing);
              (* The memory model, as [hardware_limits] reads it: an integrated part shares host
                 DRAM (minix's gfx1151), a discrete one has its own (tuf's gfx1102) --
                 [unified_addressing] reads false on both. gh1133_cells.sh's HIP kprof step states
                 it from here (gh-ocannl-1392). *)
              ("integrated", [%sexp_of: bool] attributes.integrated);
              (* The DEVICE half of [mma_supported], read through the predicate the backend gates
                 on, so a verifier can tell a device that can never tensorize from a host missing
                 the rocWMMA headers -- [hardware_limits.mma] reports only the conjunction.
                 tools/machine-verify.sh pairs it with its own header probe to assert the capability
                 where both halves hold (gh-ocannl-1070). *)
              ("tile_mma_eligible", [%sexp_of: bool] (tile_mma_eligible attributes));
            ]
          in
          Sexp.message "device" props)
    in
    Sexp.List (Sexp.Atom "hip_devices" :: Array.to_list device_properties)

  (* [H.Provenance.device_firmware]'s reading -- the vbios and each firmware block amdgpu exposes
     under the device's PCI directory -- located from the cached attributes, since hipjit's own
     re-queries the device properties. No entries where sysfs has none (Windows, where the display
     driver's version covers the firmware). *)
  let device_firmware (a : H.Device.attributes) =
    let dir =
      Printf.sprintf "/sys/bus/pci/devices/%04x:%02x:%02x.0" a.pci_domain_id a.pci_bus_id
        a.pci_device_id
    in
    let fw_dir = Stdlib.Filename.concat dir "fw_version" in
    let blocks =
      match Stdlib.Sys.readdir fw_dir with
      | names -> List.sort (Array.to_list names) ~compare:String.compare
      | exception Stdlib.Sys_error _ -> []
    in
    ("vbios_version", Stdlib.Filename.concat dir "vbios_version")
    :: List.map blocks ~f:(fun block ->
        ("fw_version/" ^ block, Stdlib.Filename.concat fw_dir block))
    |> List.filter_map ~f:(fun (key, path) ->
        Option.map (Utils.capability_file path) ~f:(fun value -> (key, value)))

  (* gh-ocannl-1026: what the runtime and hiprtc version numbers do not convey.
     [hipDriverGetVersion] is [HIP_VERSION] on AMD, so the kernel driver comes from hipjit's
     host-wide reading, the firmware from the device's own sysfs; the HIP-stack libraries are the
     files the loader mapped, read after the header probes so the lazily loaded comgr and LLVM are
     among them, and stamped by path, size and mtime -- the compiler-executable boundary, since LLVM
     alone is hundreds of megabytes. Each observation contributes independently; one that cannot be
     made is absent, not a failure.

     Split in two at the device-init deadline: [timing_identity], guarded, makes every driver query
     -- the versions, and the device set the probes compile for -- and records them in its own
     signature; [complete_timing_identity], which [Backends] runs after it outside the bound, reads
     that call's signature back, compiles the probes and reads the files. Only the header probes
     need the whole device set, so a device that cannot be enumerated drops those alone. *)
  let observe f =
    try f () with H.Hip_error _ | Hiprtc.Hiprtc_error _ | Hiprtc.Library_not_found _ -> None

  let complete_timing_identity (device : device) (identity : Backend_intf.timing_identity) =
    let recorded =
      match identity.toolchain_signature with
      | Some (Sexp.List (Sexp.Atom "hip_toolchain" :: fields)) -> fields
      | _ -> []
    in
    let probe_targets =
      List.find_map recorded ~f:(function
        | Sexp.List [ Sexp.Atom "probe_targets"; targets ] ->
            Some ([%of_sexp: (string * bool) list] targets)
        | _ -> None)
    in
    let field name value = Sexp.List [ Sexp.Atom name; value ] in
    let headers name ~with_rocwmma =
      Option.bind probe_targets ~f:(fun targets ->
          observe (fun () ->
              (* [mma_supported]'s predicate, over the recorded device set. *)
              if
                with_rocwmma
                && not
                     ((not (List.is_empty targets))
                     && List.for_all targets ~f:snd
                     && Option.is_some (rocwmma_include_dir ()))
              then None
              else
                let observed, unavailable =
                  observed_headers ~with_rocwmma ~target_archs:(List.map targets ~f:fst)
                in
                match
                  Option.to_list
                    (Option.map observed ~f:(fun (count, digest) ->
                         field name ([%sexp_of: int * string] (count, digest))))
                  @
                  if List.is_empty unavailable then []
                  else [ field (name ^ "_unavailable") ([%sexp_of: string list] unavailable) ]
                with
                | [] -> None
                | fields -> Some fields))
    in
    (* Probed before the libraries are read, so they include what the compiles loaded. *)
    let headers =
      List.concat
        (List.filter_opt
           [ headers "headers" ~with_rocwmma:false; headers "rocwmma_headers" ~with_rocwmma:true ])
    in
    let entries name = function
      | [] -> None
      | l -> Some (field name ([%sexp_of: (string * string) list] l))
    in
    let library_stamp (library : H.Provenance.library) =
      ( library.component,
        match Unix.stat library.path with
        | st -> Printf.sprintf "%s:%d:%.0f" library.path st.Unix.st_size st.Unix.st_mtime
        | exception Unix.Unix_error _ -> library.path )
    in
    (* Alignment can hold the phase lock while waiting for the metadata deadline. Only force the
       shared probe here, after leaving that deadline. Either status distinguishes these timings
       from older keys that recorded just the hardware period. *)
    let phase_probe =
      Stdlib.Mutex.protect device.dev.timing_phase_lock (fun () ->
          Option.map (Lazy.force device.dev.timing_phase_probe) ~f:(fun probe ->
              field "timing_phase_probe"
                (Sexp.Atom (if Result.is_ok probe then "ready" else "unavailable"))))
    in
    let observed =
      List.filter_opt
        [
          phase_probe;
          entries "driver" (H.Provenance.driver ());
          (* Cached by the guarded call that produced [identity]: no driver query. *)
          observe (fun () ->
              entries "firmware"
                (device_firmware (device_attributes ~ordinal:device.ordinal device.dev.dev)));
          entries "libraries" (List.map (H.Provenance.loaded_libraries ()) ~f:library_stamp);
        ]
      @ headers
    in
    let completed =
      match recorded @ observed with
      | [] -> identity
      | fields ->
          {
            identity with
            toolchain_signature = Some (Sexp.List (Sexp.Atom "hip_toolchain" :: fields));
          }
    in
    (* Last, once every observation is in: a compile racing this lookup caches its code under the
       generation before it, which the identity returned here never reuses. *)
    Atomic.incr header_epoch;
    completed

  (* The guarded half: the versions, and the device set the probes compile for -- each device's
     architecture and whether it renders rocWMMA tiles. *)
  let timing_toolchain (device : device) =
    let probe_targets =
      match
        List.init (num_devices ()) ~f:(fun ordinal ->
            let a =
              device_attributes ~ordinal
                (if ordinal = device.ordinal then device.dev.dev else H.Device.get ~ordinal)
            in
            (a.gcn_arch_name, tile_mma_eligible a))
      with
      | targets -> Some ("probe_targets", [%sexp_of: (string * bool) list] targets)
      | exception H.Hip_error _ -> None
    in
    match
      List.filter_opt
        [
          observe (fun () -> Some ("runtime", [%sexp_of: int] (H.runtime_get_version ())));
          observe (fun () -> Some ("hiprtc", [%sexp_of: int * int] (Hiprtc.version ())));
          probe_targets;
        ]
    with
    | [] -> None
    | fields -> Some (Sexp.message "hip_toolchain" fields)

  (* Conservative per-workgroup device limits for the schedule layer (schedule-ir-optops §6):
     minimum across devices, so code compiled once is valid wherever it links. *)
  (* Memoized behind [lazy]: driver init and device enumeration must not run at backend-module
     initialization ([num_devices] forces [ensure_initialized]). *)
  (* Concrete static capabilities separate mixed devices without changing the conservative
     construction limits. *)
  let timing_identity (device : device) =
    try
      let attributes = device_attributes ~ordinal:device.ordinal device.dev.dev in
      let queue_phase =
        Option.map (timing_phase_period attributes) ~f:(fun period ->
            ("timing_queue_phase", [%sexp_of: int] period))
        |> Option.to_list
      in
      Some
        {
          Backend_intf.device_signature =
            Sexp.to_string
              (Sexp.message "device_capabilities"
                 ([
                    ("name", Sexp.Atom attributes.name);
                    ("gcn_arch_name", Sexp.Atom attributes.gcn_arch_name);
                    ("multiprocessor_count", [%sexp_of: int] attributes.multiprocessor_count);
                    ("clock_rate", [%sexp_of: int] attributes.clock_rate);
                    ("memory_clock_rate", [%sexp_of: int] attributes.memory_clock_rate);
                    ("memory_bus_width", [%sexp_of: int] attributes.memory_bus_width);
                    ("total_global_mem", [%sexp_of: int] attributes.total_global_mem);
                    ("l2_cache_size", [%sexp_of: int] attributes.l2_cache_size);
                    ("max_threads_per_block", [%sexp_of: int] attributes.max_threads_per_block);
                    ( "max_threads_per_multiprocessor",
                      [%sexp_of: int] attributes.max_threads_per_multiprocessor );
                    ("shared_mem_per_block", [%sexp_of: int] attributes.shared_mem_per_block);
                    ( "shared_mem_per_multiprocessor",
                      [%sexp_of: int] attributes.shared_mem_per_multiprocessor );
                    ("regs_per_block", [%sexp_of: int] attributes.regs_per_block);
                    ("warp_size", [%sexp_of: int] attributes.warp_size);
                  ]
                 @ queue_phase));
          toolchain_signature = timing_toolchain device;
        }
    with H.Hip_error _ -> None

  let hardware_limits =
    let limits =
      lazy
        (let attrs =
           Array.init (num_devices ()) ~f:(fun ordinal ->
               H.Device.get_attributes (H.Device.get ~ordinal))
         in
         let min_over f = Array.map attrs ~f |> Array.min_elt ~compare:Int.compare in
         (* The lane group the shuffles assume: 32 lanes, wave64 CDNA parts included (their shuffles
            pass an explicit width of 32), so [simdgroup_width] and the rates fitted on wave32 parts
            read it. Residency rounds by [workgroup_residency]'s [mp_warp_size], while the
            transaction count reads [device_wavefronts] over every queried device independently of
            residency classification (gh-ocannl-2567, gh-ocannl-2864). *)
         let wave = 32 in
         let hip_devices =
           Array.to_list attrs
           |> List.map ~f:(fun (a : H.Device.attributes) ->
               {
                 Backend_intf.hip_gcn_arch_name = a.gcn_arch_name;
                 hip_warp_size = a.warp_size;
                 hip_integrated = a.integrated;
                 hip_multiprocessor_count = a.multiprocessor_count;
                 hip_max_threads_per_multiprocessor = a.max_threads_per_multiprocessor;
                 hip_shared_mem_per_multiprocessor = a.shared_mem_per_multiprocessor;
               })
         in
         let rates =
           Hip_limits.ranking_rates ~wave
             (Array.map attrs ~f:(fun (a : H.Device.attributes) ->
                  {
                    Hip_limits.integrated = a.integrated;
                    gcn_arch_name = a.gcn_arch_name;
                    warp_size = a.warp_size;
                  }))
         in
         {
           Backend_intf.max_threads_per_workgroup =
             min_over (fun (a : H.Device.attributes) -> a.max_threads_per_block);
           max_workgroup_memory_bytes =
             min_over (fun (a : H.Device.attributes) -> a.shared_mem_per_block);
           (* Classify each device's LDS residency unit independently of MMA support
              (gh-ocannl-2518): RDNA3/4 wave32 uses 128 KiB per WGP, CDNA wave64 uses per-CU
              [shared_mem_per_multiprocessor], and unknown units (including unverified gfx10) return
              [None] per device rather than entering the CU branch. *)
           workgroup_residency = Backend_intf.hip_workgroup_residency_of_devices hip_devices;
           max_thread_private_bytes = Some (compiler_frame_limit_bytes - frame_reserve_bytes);
           (* Per-dimension workgroup caps (gh-ocannl-679), from the same queried [max_threads_dim]
              the dump above surfaces. On the AMD parts seen so far it reads (1024, 1024, 1024) --
              equal to [max_threads_per_block], so on those devices every per-dimension violation is
              also a product violation and this row never fires alone. It is CUDA, whose [.z] is 64,
              that the row exists for; filling it here keeps the two backends' gates identical
              rather than making the caller ask which backend it is on. *)
           max_workgroup_dims =
             (match
                ( min_over (fun (a : H.Device.attributes) ->
                      let x, _, _ = a.max_threads_dim in
                      x),
                  min_over (fun (a : H.Device.attributes) ->
                      let _, y, _ = a.max_threads_dim in
                      y),
                  min_over (fun (a : H.Device.attributes) ->
                      let _, _, z = a.max_threads_dim in
                      z) )
              with
             | Some x, Some y, Some z -> Some (x, y, z)
             | _ -> None);
           (* maxGridSize[0] bounds groups before hipjit narrows the argument to unsigned 32 bits.
              Independently, hip_runtime_api.h (hipModuleLaunchKernel) requires gridDim * blockDim <
              2^32 on each axis. *)
           max_grid_x =
             min_over (fun (a : H.Device.attributes) ->
                 let x, _, _ = a.max_grid_size in
                 x);
           max_work_items_per_dim = Some 0xffff_ffff;
           (* One cap for both smaller dimensions (see [Backend_intf.max_grid_yz]): the smaller of
              the queried .y and .z components, so the gate is never looser than the device on
              either. On the AMD devices seen so far they coincide. *)
           max_bound_pools = None;
           max_grid_yz =
             min_over (fun (a : H.Device.attributes) ->
                 let _, y, z = a.max_grid_size in
                 Int.min y z);
           (* Cooperative tile-MMA via rocWMMA, populated per call below from [mma_supported] so
              in-process environment changes stay synchronized with [mma_syntax] and
              [rocwmma_include_options]. *)
           mma = None;
           simd_vector = Ir.Vector_file.none;
           native_fp16_arithmetic = false;
           simdgroup_width = Some wave;
           (* gh-ocannl-1124: measured false on gfx1151; see the field. *)
           lane_scalar_recompute_cheap = false;
           (* gh-ocannl-1168: unmeasured beyond one simdgroup; see the field. *)
           lane_all_reduce_simdgroups = 1;
           (* gh-ocannl-1184: clean cached confirmation loses with block 16 on both gfx1151 unified
              and gfx1102 discrete. Keep the two-pass rewrite under auto; other HIP targets are
              unmeasured. *)
           online_softmax_auto_block = 0;
           worker_pool_tag = None;
           (* Filled fresh by the accessor below, not here: both inputs are process-mutable
              ([Train.CDSL.enable_all_debugs] flips the debug settings at any point), and this
              record is memoized (Codex P1 on PR #337). *)
           codegen_tag = None;
           (* Advisory roofline envelope (gh-ocannl-491): documented rough constants for the targets
              this backend runs on. Flops: RDNA3-class dGPU/APU ~10 fp32 TFLOP/s — the model only
              ranks, so a class-typical number suffices. Bandwidth is a class CEILING per the
              [hardware_limits] contract (gh-ocannl-578): the previous 2.5e11 (Strix-Halo-class
              LPDDR5X) sat below what CDNA parts sustain — MI300-family HBM3/3e reaches ~5.3-6 TB/s.
              Per-device queries remain calibration follow-up work. *)
           peak_flops = Some 1.0e13;
           peak_memory_bandwidth = Some 6.0e12;
           (* gh-ocannl-1253 / gh-ocannl-1442 / gh-ocannl-1479 / gh-ocannl-1600 / gh-ocannl-1821 /
              gh-ocannl-2262 / gh-ocannl-2280 / gh-ocannl-2532: class- and RDNA-wave32-gated ranking
              rates, delegated to {!Hip_limits.ranking_rates} so multi-device combinations
              (including mixed integrated+discrete hosts) are tested without hardware. *)
           cache_capacity_bytes = rates.cache_capacity;
           cache_bandwidth = rates.cache_rate;
           issue_rate = rates.scalar_rate;
           dram_bandwidth = rates.dram_rate;
           (* gh-ocannl-1495: unmeasured here; rocWMMA loads whole fragments, so no operand is a
              per-lane device gather anyway. *)
           mma_rate = None;
           device_gather_rate = None;
           max_resident_threads =
             min_over (fun (a : H.Device.attributes) ->
                 a.multiprocessor_count * a.max_threads_per_multiprocessor);
           multiprocessors = min_over (fun (a : H.Device.attributes) -> a.multiprocessor_count);
           fill_threads = rates.saturation_threads;
           (* gh-ocannl-1639: unfitted -- no HIP leg measured the ILP cap: the thread-only fill. *)
           fill_chains = None;
           transaction_rate = rates.sector_rate;
           device_wavefronts = Backend_intf.hip_device_wavefronts_of_devices hip_devices;
           workgroup_bytes_per_multiprocessor = rates.workgroup_capacity;
           staged_copy_rate = rates.copy_rate;
           staged_idle_rate = rates.idle_rate;
           shared_load_rate = rates.shared_rate;
           fill_lane_width = rates.lane_width;
           barrier_rate = rates.sync_rate;
           (* gh-ocannl-1092: advisory per-format dense RDNA3 WMMA peaks (reporting-only, never
              feeds autotune ranking or bound pruning), populated per call below from
              [mma_supported] so CDNA and header-less hosts stay [None]. *)
           mma_peak_f16 = None;
           mma_peak_bf16 = None;
           mma_peak_tf32 = None;
           mma_peak_fp8 = None;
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
       them are mutable within a process (Codex P1/P2 on PR #337). [mma_supported] is recomputed
       here too because [rocwmma_include_dir] tracks the cached SDK dir and first-compile latched
       process environment state (gh-ocannl-2866). *)
    let codegen_tag () =
      Cuda_like_config.Hip.codegen_tag ~target_archs:(hiprtc_target_archs ()) ()
    in
    fun () ->
      let mma_ok = mma_supported () in
      {
        (Lazy.force limits) with
        Backend_intf.mma = Option.some_if mma_ok Hip_mma.capability;
        mma_peak_f16 = Option.some_if mma_ok Hip_mma.mma_peak_f16;
        mma_peak_bf16 = Option.some_if mma_ok Hip_mma.mma_peak_bf16;
        codegen_tag = Some (codegen_tag ());
      }

  (* hiprtc's verdict on generated code, classified as CUDA's [classify_failure] classifies nvrtc's
     (ahrefs/ocannl#1387): [HIPRTC_ERROR_COMPILATION] means the compiler read our HIP C++ and
     rejected it, before anything was allocated or launched, so it is a typed decline of that kernel
     at the cc backend's ["compiler"] stage. Left to the common policy it was [Fatal] under
     [strict_failure_classification] for [Candidate] and [User_schedule] provenance alike, so one
     rejected kernel ended a tuner search, or the isolated per-kernel table partway (41 of 100
     kernels on cifar_resnet).

     This status only, for the reason CUDA gives: every other hiprtc status (an option it does not
     accept, an internal error) is the toolchain's and fails every candidate alike, so it must
     propagate rather than become a silent "nothing worked". So must a header hiprtc could not open
     ([hip/hip_fp16.h] without an SDK include path, an incomplete rocWMMA tree), which it reports
     under this very status: [C_syntax.missing_include] reads it off the log. The gh-ocannl-1313
     frame-size refusal also arrives as [HIPRTC_ERROR_COMPILATION] and so lands here too, inside the
     reserve band [compiler_frame_limit_bytes] leaves; it is reported as the compiler's rejection
     rather than as a [Resource_exceeded] with numbers parsed out of a log. Rejected extra compiler
     options can also use this status; [compile_kernels] diagnoses those before this fallback. HIP
     driver errors stay unclassified: no HIP fault has been characterized the way CUDA's are. *)
  let classify_failure phase exn =
    match exn with
    | Hiprtc.Hiprtc_error { status; message } -> (
        let status = hiprtc_status_name status in
        let claim = C_syntax.codegen_bug_claim ~artifact:"the generated .hip file" in
        match status with
        | "HIPRTC_ERROR_COMPILATION" when not (C_syntax.missing_include message) ->
            Some
              {
                Schedule_outcome.phase;
                cause =
                  Schedule_outcome.Backend_rejected
                    {
                      backend = name;
                      stage = "compiler";
                      severity = Schedule_outcome.Compiler_bug;
                      detail =
                        [%string
                          "OCANNL hip backend: generated code failed to compile (%{status}).\n\
                           %{claim}\n\
                           hiprtc output:\n\
                           %{message}"];
                    };
                execution_effect = Schedule_outcome.No_device_writes;
              }
        | _ -> None)
    | _ -> None
end
