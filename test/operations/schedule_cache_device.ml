(* gh-ocannl-594: construction limits describe link-anywhere validity; timed evidence belongs to one
   concrete device/toolchain. Missing identity must not even open either persistent store. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Cache_plant = Test_utils.Cache_plant
module SC = Ir.Schedule_cache
module BI = Ir.Backend_intf
module FI = Ir.Resource_fault_injection

module No_identity_driver : module type of Autotune.Context_driver = struct
  include Autotune.Context_driver

  let timing_identity _ = None
end

module No_identity = Autotune.Make (No_identity_driver)

let force_no_identity =
  let mode =
    Option.value
      (Stdlib.Sys.getenv_opt "OCANNL_TOOL_TEST_TIMING_IDENTITY")
      ~default:"device-identity"
  in
  (* Verdict keys each action by argv. Check the argument against the seam's setting so the record
     identifies the mode that actually ran. *)
  match (mode, Array.to_list Stdlib.Sys.argv) with
  (* A fixture child (below) inherits either mode's environment and uses the real identity. *)
  | _, [ _; "child"; _ ] -> false
  | "no-identity", [ _; "no-identity" ] -> true
  | "device-identity", ([ _ ] | [ _; "device-identity" ]) -> false
  | _ -> failwith "the timing-identity mode and action argument disagree"

let timing_identity, tune =
  if force_no_identity then (No_identity_driver.timing_identity, No_identity.tune)
  else (Context.timing_identity, Autotune.tune)

let cache_dir = "autotune_cache_device"
let absent_cache_dir = "autotune_cache_device_absent"

let clean dir =
  if Stdlib.Sys.file_exists dir then (
    Array.iter (Stdlib.Sys.readdir dir) ~f:(fun f ->
        Stdlib.Sys.remove (Stdlib.Filename.concat dir f));
    Stdlib.Sys.rmdir dir)

let schedule_entry canon backend =
  Cache_plant.entry ~backend ~source_digest:(SC.digest canon) ~best_ms:1. ~baseline_ms:2. ()

(* The driver build a CUDA toolchain signature keys: [(cuda_toolchain ... (driver_build <atom>))].
   An empty atom keys nothing. *)
let driver_build_of_signature signature =
  match signature with
  | Sexp.List (Sexp.Atom "cuda_toolchain" :: fields) ->
      List.find_map fields ~f:(function
        | Sexp.List [ Sexp.Atom "driver_build"; Sexp.Atom build ] when not (String.is_empty build)
          ->
            Some build
        | _ -> None)
  | _ -> None

let field_of signature name =
  let fields =
    match signature with
    | Some (Sexp.List (Sexp.Atom _ :: fields)) | Some (Sexp.List fields) -> fields
    | _ -> []
  in
  List.find_map fields ~f:(function
    | Sexp.List [ Sexp.Atom key; value ] when String.equal key name -> Some value
    | Sexp.List (Sexp.Atom key :: (_ :: _ :: _ as values)) when String.equal key name ->
        Some (Sexp.List values)
    | _ -> None)

(* Each mapped file with the address ranges it occupies. *)
let mappings () =
  Stdio.In_channel.read_lines "/proc/self/maps"
  |> List.filter_map ~f:(fun line ->
      match (String.lsplit2 line ~on:'/', String.lsplit2 line ~on:' ') with
      | Some (_, path), Some (range, _) -> (
          match String.lsplit2 range ~on:'-' with
          | Some (lo, hi) ->
              Some ("/" ^ path, (Int64.of_string ("0x" ^ lo), Int64.of_string ("0x" ^ hi)))
          | None -> None)
      | _ -> None)

(* The resolved entry points, each with its provider's path and digest. *)
let providers_of signature =
  match field_of signature "openmp_runtime" with
  | Some entries -> ( try [%of_sexp: (string * string * string) list] entries with _ -> [])
  | None -> []

(* The address the loader resolves for [symbol] in an image already loaded: [None] where the image
   is not loaded or resolves no such symbol -- the C library, say. *)
let entry_address ~symbol file =
  match Dl.dlopen ~filename:file ~flags:[ Dl.RTLD_NOW; Dl.RTLD_NOLOAD ] with
  | exception Dl.DL_error _ -> None
  | handle ->
      let address =
        match Dl.dlsym ~handle ~symbol with
        | exception Dl.DL_error _ -> None
        | address -> Some (Int64.of_nativeint address)
      in
      Dl.dlclose ~handle;
      address

(* The image the loader attributes [address] to ([dladdr]): [None] where it names none. *)
module Dl_info = struct
  open Ctypes

  type t

  let t : t structure typ = structure "Dl_info"
  let fname = field t "dli_fname" string_opt
  let _fbase = field t "dli_fbase" (ptr void)
  let _sname = field t "dli_sname" string_opt
  let _saddr = field t "dli_saddr" (ptr void)
  let () = seal t
end

let image_owning address =
  (* POSIX only: native Windows has no [dladdr], so the claims gated on it skip there. *)
  if Stdlib.Sys.win32 then None
  else
    match Foreign.foreign "dladdr" Ctypes.(ptr void @-> ptr Dl_info.t @-> returning int) with
    | exception Dl.DL_error _ -> None
    | dladdr ->
        let info = Ctypes.make Dl_info.t in
        if dladdr (Ctypes.ptr_of_raw_address address) (Ctypes.addr info) = 0 then None
        else
          Option.map (Ctypes.getf info Dl_info.fname) ~f:(fun path ->
              try Unix.realpath path with Unix.Unix_error _ -> path)

(* gh-ocannl-1026: fixtures that need a fresh process -- an environment the backend reads once
   (LD_PRELOAD, HIP_PATH), or a first use no earlier query has warmed. A child prints each identity
   it observes as [identity<TAB>device<TAB>toolchain] ([-] for none, the toolchain signature in
   [Sexp.to_string]'s layout) and makes no claim. *)
let print_identity (identity : BI.timing_identity option) =
  Stdio.printf "identity\t%s\t%s\n%!"
    (Option.value_map identity ~default:"-" ~f:(fun i -> i.device_signature))
    (Option.value_map
       (Option.bind identity ~f:(fun i -> i.toolchain_signature))
       ~default:"-" ~f:Sexp.to_string)

let child_identity ~device ~toolchain =
  {
    BI.device_signature = device;
    toolchain_signature =
      (if String.equal toolchain "-" then None else Some (Sexplib.Sexp.of_string toolchain));
  }

let () =
  match Array.to_list Stdlib.Sys.argv with
  | [ _; "child"; "openmp" ] ->
      (* Each named provider checked here, where it is loaded: [provider<TAB>symbol<TAB>path<TAB>
         resolves it, by its content<TAB>holds it in its own mapping, or [na] without procfs]. *)
      let identity = Context.timing_identity (Context.auto ()) in
      print_identity identity;
      (* Whether the backend's provider probe was built and loaded: it stays mapped, unlinked. *)
      if Stdlib.Sys.file_exists "/proc/self/maps" then
        Stdio.printf "probe_mapped\t%b\n%!"
          (List.exists (mappings ()) ~f:(fun (file, _) ->
               String.is_substring file ~substring:"ocannl_openmp_provider"));
      List.iter
        (providers_of (Option.bind identity ~f:(fun i -> i.toolchain_signature)))
        ~f:(fun (symbol, path, digest) ->
          let resolved = try Unix.realpath path with Unix.Unix_error _ -> path in
          let address = entry_address ~symbol resolved in
          Stdio.printf "provider\t%s\t%s\t%b\t%s\n%!" symbol resolved
            (Option.is_some address
            && String.equal digest (Stdlib.Digest.to_hex (Stdlib.Digest.file path)))
            (if not (Stdlib.Sys.file_exists "/proc/self/maps") then "na"
             else
               Bool.to_string
                 (Option.exists address ~f:(fun address ->
                      List.exists (mappings ()) ~f:(fun (owner, (lo, hi)) ->
                          String.equal owner resolved
                          && Int64.(lo <= address)
                          && Int64.(address < hi))))));
      Stdlib.exit 0
  | [ _; "child"; "hip-tree" ] ->
      let ctx = Context.auto () in
      (* Two first lookups at once, then a rocWMMA-only header edited in place where the tree has
         one. *)
      let other = Stdlib.Domain.spawn (fun () -> Context.timing_identity ctx) in
      let mine = Context.timing_identity ctx in
      print_identity mine;
      print_identity (Stdlib.Domain.join other);
      let header =
        Stdlib.Filename.concat
          (Stdlib.Sys.getenv "LOCALAPPDATA")
          "hip_path_link/include/rocwmma/rocwmma.hpp"
      in
      if Stdlib.Sys.file_exists header then (
        let { Unix.st_atime; st_mtime; _ } = Unix.stat header in
        Stdio.Out_channel.write_all header
          ~data:
            (String.substr_replace_all
               (Stdio.In_channel.read_all header)
               ~pattern:"// ocannl-probe-A" ~with_:"// ocannl-probe-B");
        Unix.utimes header st_atime st_mtime);
      print_identity (Context.timing_identity ctx);
      Stdlib.exit 0
  | _ -> ()

(* Builds the child's environment: [env] overrides prepended onto [inherited] with both [unset] and
   every overridden name stripped case-insensitively, so a child on native Windows never inherits a
   duplicate binding alongside an override. *)
let child_env ?(unset = []) ~env inherited =
  let override_names = List.map env ~f:fst in
  let overrides = Array.of_list (List.map env ~f:(fun (name, value) -> name ^ "=" ^ value)) in
  Array.append overrides (Fresh_process.strip_env_vars ~names:(unset @ override_names) inherited)

(* Runs this executable as [child mode] with [env] overriding the inherited environment, and reads
   the identities it printed. *)
let child_lines ?(unset = []) ~env mode =
  let out = Stdlib.Filename.temp_file "ocannl_identity_child_" ".out" in
  let fd = Unix.openfile out [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
  let exe = Stdlib.Sys.executable_name in
  let pid =
    Unix.create_process_env exe [| exe; "child"; mode |]
      (child_env ~unset ~env (Unix.environment ()))
      Unix.stdin fd Unix.stderr
  in
  Unix.close fd;
  let _, status = Unix.waitpid [] pid in
  let lines = Stdio.In_channel.read_lines out in
  Stdlib.Sys.remove out;
  match status with Unix.WEXITED 0 -> List.map lines ~f:(String.split ~on:'\t') | _ -> []

let child_identities ?unset ~env mode =
  List.filter_map (child_lines ?unset ~env mode) ~f:(function
    | [ "identity"; "-"; _ ] -> Some None
    | [ "identity"; device; toolchain ] -> Some (Some (child_identity ~device ~toolchain))
    | _ -> None)

let () =
  let registry uuid = "  \"IOPlatformUUID\" = \"" ^ uuid ^ "\"\n" in
  let host_a = "01234567-89AB-CDEF-0123-456789ABCDEF" in
  let host_b = "11234567-89AB-CDEF-0123-456789ABCDEF" in
  let host = Utils.macos_platform_uuid in
  p "hardware UUID discovery normalizes case"
    (Option.equal String.equal (host (registry host_a)) (host (registry (String.lowercase host_a))));
  p "distinct hardware UUIDs separate otherwise identical hosts"
    (match (host (registry host_a), host (registry host_b)) with
    | Some a, Some b -> not (String.equal a b)
    | _ -> false);
  p_none "missing, malformed and placeholder UUIDs decline identity"
    [ ""; registry ""; registry "not-a-uuid"; registry "00000000-0000-0000-0000-000000000000" ]
    ~f:(fun text -> Option.is_some (host text));
  (* gh-ocannl-1026: a package manager replaces a header by one of equal length and restores its
     timestamp; only the content can tell the two apart. *)
  let header = Stdlib.Filename.temp_file "ocannl_header_digest_" ".h" in
  let { Unix.st_mtime; st_atime; _ } = Unix.stat header in
  let write data =
    Stdio.Out_channel.write_all header ~data;
    Unix.utimes header st_atime st_mtime
  in
  write "#define PROBE_VALUE 1\n";
  let original = Utils.files_content_digest [ header ] in
  write "#define PROBE_VALUE 2\n";
  let replaced = Utils.files_content_digest [ header ] in
  write "#define PROBE_VALUE 1\n";
  let restored = Utils.files_content_digest [ header ] in
  Stdlib.Sys.remove header;
  p "an equal-length header replacement under a restored mtime moves the content digest"
    (Option.is_some original && not (Option.equal String.equal original replaced));
  p "unchanged header content keeps the content digest"
    (Option.is_some original && Option.equal String.equal original restored);
  p "an unreadable header leaves the content digest unavailable"
    (Option.is_none (Utils.files_content_digest [ header ]));
  p "child_env strips unset and overridden names case-insensitively before prepending overrides"
    (let env =
       child_env ~unset:[ "HIP_PATH"; "ROCWMMA_PATH" ]
         ~env:
           [
             ("LOCALAPPDATA", "/tmp/root");
             ("OCANNL_CC_BACKEND_COMPILER_COMMAND", "gcc -include defs.h");
           ]
         [|
           "hip_path=/opt/rocm";
           "ROCWMMA_PATH=/opt/rocwmma";
           "localappdata=/Users/old";
           "LOCALAPPDATA=/Users/older";
           "ocannl_cc_backend_compiler_command=clang";
           "LOCALAPPDATA_EXTRA=keep";
           "PATH=/usr/bin";
           "MALFORMED";
         |]
       |> Array.to_list
     in
     List.equal String.equal env
       [
         "LOCALAPPDATA=/tmp/root";
         "OCANNL_CC_BACKEND_COMPILER_COMMAND=gcc -include defs.h";
         "LOCALAPPDATA_EXTRA=keep";
         "PATH=/usr/bin";
         "MALFORMED";
       ]);
  clean cache_dir;
  clean absent_cache_dir;
  let x = TDSL.ndarray [| 1.; 2.; 3.; 4. |] ~label:[ "device_identity_x" ] ~output_dims:[ 4 ] () in
  let%op y = x + x in
  let comp = Train.forward y in
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  let limits = Context.hardware_limits ctx in
  let capabilities = Context.codegen_capabilities ctx in
  let construction = BI.sexp_of_hardware_limits limits in
  let identity = timing_identity ctx in
  if force_no_identity && Option.is_some identity then
    Verdict.fail "the forcing leg requires a driver without timing identity";
  Stdio.eprintf "backend=%s; timing identity (not part of the golden): %s\n%!" backend
    (Sexp.to_string_hum ([%sexp_of: BI.timing_identity option] identity));
  p "identity queries preserve conservative construction limits"
    (Sexp.equal construction (BI.sexp_of_hardware_limits (Context.hardware_limits ctx)));
  (* [limits_field_classes] checks membership with every field populated. Here the retained fields
     must keep their order and values for the running backend, even with an optional untimed
     advisory populated. *)
  let limits_with_chains =
    Limits_fixtures.with_untimed limits (fun u -> { u with fill_chains = Some 8 })
  in
  let projected = BI.Limits_key.sexp_of_t (BI.limits_key limits_with_chains) in
  let projection_agrees =
    match (BI.sexp_of_hardware_limits limits_with_chains, projected) with
    | Sexp.List fields, Sexp.List key_fields ->
        let in_key = function
          | Sexp.List (Sexp.Atom name :: _) ->
              List.exists key_fields ~f:(function
                | Sexp.List (Sexp.Atom key_name :: _) -> String.equal name key_name
                | _ -> false)
          | _ -> false
        in
        Sexp.equal (Sexp.List (List.filter fields ~f:in_key)) projected
    | _ -> false
  in
  p "the cache key's limits projection preserves the record's field order and values"
    projection_agrees;
  p "a concrete context's identity is stable"
    (Option.equal BI.equal_timing_identity identity (timing_identity ctx));
  (match identity with
  | Some identity ->
      p "the available identity contains concrete device facts"
        (not (String.is_empty identity.device_signature))
  | None ->
      skipped ~aggregation:`Environment ~backend
        "the available identity contains concrete device facts");
  (* A real procfs record: spaces, parentheses and an [@] -- an atom [Sexp.to_string] quotes. *)
  let procfs_build =
    "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.70.06  Release Build  \
     (dvs-builder@U22-I3-H15-02-4)  Sat Oct 31 19:11:53 UTC 2026"
  in
  let signature build =
    Sexp.message "cuda_toolchain"
      ([ ("driver_api", [%sexp_of: int] 13000); ("nvrtc", [%sexp_of: int * int] (13, 0)) ]
      @ Option.to_list (Option.map build ~f:(fun s -> ("driver_build", Sexp.Atom s))))
  in
  p_all "a signature gives its driver build" [ procfs_build; "620.70.06" ] ~f:(fun build ->
      Option.equal String.equal (driver_build_of_signature (signature (Some build))) (Some build));
  p_none "a signature without a non-empty driver build keys none" [ None; Some "" ] ~f:(fun build ->
      Option.is_some (driver_build_of_signature (signature build)));
  let cuda = Verdict.leg ~when_:(String.equal backend "cuda") ~on:backend () in
  in_leg ~leg:cuda "CUDA timing identity records the observed driver and NVRTC versions"
    (fun label ->
      let api, nvrtc = Schedule_cache_cuda.versions () in
      let build = Utils.capability_file "/proc/driver/nvidia/version" in
      let expected =
        Sexp.message "cuda_toolchain"
          ([ ("driver_api", [%sexp_of: int] api); ("nvrtc", [%sexp_of: int * int] nvrtc) ]
          @ Option.to_list (Option.map build ~f:(fun s -> ("driver_build", Sexp.Atom s))))
      in
      p label
        (Option.equal Sexp.equal
           (Option.bind (Context.timing_identity ctx) ~f:(fun i -> i.toolchain_signature))
           (Some expected)));
  (* The claim above derives its driver build through the reader the backend uses, so an absent or
     unreadable record would pass it vacuously. Where the record exists, the key must carry it. *)
  let procfs =
    Verdict.sub_leg ~aggregation:`Environment cuda
      ~when_:(lazy (Stdlib.Sys.file_exists "/proc/driver/nvidia/version"))
      ~on:"a host without /proc/driver/nvidia/version"
  in
  in_leg ~leg:procfs "CUDA timing identity keys the NVIDIA driver build where procfs records one"
    (fun label ->
      p label
        (Option.is_some
           (Option.bind (Context.timing_identity ctx) ~f:(fun i ->
                Option.bind i.toolchain_signature ~f:driver_build_of_signature))));
  (* gh-ocannl-1026: each toolchain observation is checked against a source the backend does not
     read it from -- procfs, the process's own mappings, the file's bytes, the loader's symbol
     resolution -- so a reader that returned nothing, or a plausible wrong value, fails the
     claim. *)
  let observed_signature () =
    Option.bind (Context.timing_identity ctx) ~f:(fun i -> i.toolchain_signature)
  in
  let field name = field_of (observed_signature ()) name in
  let has_maps = Stdlib.Sys.file_exists "/proc/self/maps" in
  let mapped path =
    let resolved = try Unix.realpath path with Unix.Unix_error _ -> path in
    List.exists (mappings ()) ~f:(fun (file, _) -> String.equal file resolved)
  in
  (* The OpenMP claims read fresh children under this run's own configuration. Their positive half
     holds only where the kernel link binds a shared runtime -- checked independently below; a
     runtime linked into each kernel leaves the identity partial by contract, and those claims then
     skip, naming why. *)
  let openmp_cc =
    Verdict.leg
      ~when_:
        (List.mem [ "cc"; "multidev_cc" ] backend ~equal:String.equal
        && List.Assoc.find (Context.host_capabilities ()) "parallel_grid" ~equal:String.equal
           |> Option.equal String.equal (Some "openmp"))
      ~on:(backend ^ " without the OpenMP grid")
      ()
  in
  (* A library built like a kernel -- the configured command, the kernel's flags and link flags --
     importing [omp_get_max_threads]: the link is shared when the loader attributes that import to
     an image other than the library itself ([dladdr], on any host). *)
  let shared_openmp_link =
    lazy
      (let dir = Stdlib.Filename.temp_dir "ocannl_openmp_linkage_" "" in
       let source = Stdlib.Filename.concat dir "linkage.c" in
       let library = Stdlib.Filename.concat dir "liblinkage.so" in
       Stdio.Out_channel.write_all source
         ~data:
           "int omp_get_max_threads(void);\n\
            int ocannl_linkage(void) { return omp_get_max_threads(); }\n";
       let built =
         Stdlib.Sys.command
           (Printf.sprintf "%s %s %s -o %s %s > %s 2>&1"
              (Context.Cc_backend.compiler_command ())
              (Stdlib.Filename.quote source)
              (Context.Cc_backend.kernel_compiler_flags ())
              (Stdlib.Filename.quote library)
              (Lazy.force Context.Cc_backend.kernel_link_flags)
              (Stdlib.Filename.quote (Stdlib.Filename.concat dir "log")))
         = 0
       in
       let shared =
         built
         &&
         match Dl.dlopen ~filename:library ~flags:[ Dl.RTLD_NOW ] with
         | exception Dl.DL_error _ -> false
         | handle -> (
             let own = try Unix.realpath library with Unix.Unix_error _ -> library in
             match Dl.dlsym ~handle ~symbol:"omp_get_max_threads" with
             | exception Dl.DL_error _ -> false
             | address ->
                 Option.exists (image_owning address) ~f:(fun owner -> not (String.equal owner own))
             )
       in
       ignore (Stdlib.Sys.command ("rm -rf " ^ Stdlib.Filename.quote dir) : int);
       shared)
  in
  let under_shared_link label claim =
    if Lazy.force shared_openmp_link then p label (claim ())
    else skipped ~aggregation:`Environment ~backend label
  in
  let openmp_child ?(env = []) ?compiler () =
    let pinned =
      Option.value_map compiler ~default:[] ~f:(fun c ->
          [ ("OCANNL_CC_BACKEND_COMPILER_COMMAND", c) ])
    in
    let lines = child_lines ~env:(env @ pinned) "openmp" in
    let identity =
      List.find_map lines ~f:(function
        | [ "identity"; device; toolchain ] when not (String.equal device "-") ->
            Some (child_identity ~device ~toolchain)
        | _ -> None)
    in
    let providers =
      List.filter_map lines ~f:(function
        | [ "provider"; symbol; path; resolves; own ] -> Some (symbol, path, resolves, own)
        | _ -> None)
    in
    let probe_mapped =
      List.find_map lines ~f:(function
        | [ "probe_mapped"; mapped ] -> Some (String.equal mapped "true")
        | _ -> None)
    in
    (identity, providers, probe_mapped)
  in
  let providers_of_child (_, providers, _) = providers in
  let plain = lazy (openmp_child ()) in
  in_leg ~leg:openmp_cc
    "cc timing identity names, for each OpenMP entry point, a loaded image resolving it, by its \
     content" (fun label ->
      under_shared_link label (fun () ->
          let providers = providers_of_child (Lazy.force plain) in
          (not (List.is_empty providers))
          && List.for_all providers ~f:(fun (_, _, resolves, _) -> String.equal resolves "true")));
  (* Each entry must lie in the named image's own mapping: an image that merely depends on the
     runtime resolves the symbol too, from the runtime's mapping. *)
  in_leg
    ~leg:(Verdict.sub_leg openmp_cc ~when_:(lazy has_maps) ~on:"a host without /proc/self/maps")
    "cc timing identity's OpenMP providers themselves define their entry points"
    (fun label ->
      under_shared_link label (fun () ->
          let providers = providers_of_child (Lazy.force plain) in
          (not (List.is_empty providers))
          && List.for_all providers ~f:(fun (_, _, _, own) -> String.equal own "true")));
  (* Two images defining [omp_get_max_threads]: a test-built one preloaded, beside the libgomp or
     libomp the probe's [-fopenmp] link loads. The loader binds that import to the preloaded image,
     and a parallel region's entry point still to the runtime, so the identity must name each. *)
  in_leg
    ~leg:(Verdict.sub_leg openmp_cc ~when_:(lazy has_maps) ~on:"a host without /proc/self/maps")
    "with omp_get_max_threads preloaded from a second image, cc timing identity names that image \
     and the runtime of the parallel-region entry point"
    (fun label ->
      under_shared_link label (fun () ->
          let dir = Stdlib.Filename.temp_dir "ocannl_openmp_preload_" "" in
          let source = Stdlib.Filename.concat dir "preload.c" in
          let library = Stdlib.Filename.concat dir "libocannl_preload.so" in
          Stdio.Out_channel.write_all source ~data:"int omp_get_max_threads(void) { return 1; }\n";
          let built =
            Stdlib.Sys.command
              (Printf.sprintf "%s -shared -fPIC -o %s %s"
                 (Context.Cc_backend.compiler_command ())
                 (Stdlib.Filename.quote library) (Stdlib.Filename.quote source))
            = 0
          in
          let preloaded = try Unix.realpath library with Unix.Unix_error _ -> library in
          let providers =
            if not built then []
            else
              List.map
                (providers_of_child (openmp_child ~env:[ ("LD_PRELOAD", library) ] ()))
                ~f:(fun (symbol, path, _, _) -> (symbol, path))
          in
          ignore (Stdlib.Sys.command ("rm -rf " ^ Stdlib.Filename.quote dir) : int);
          List.Assoc.find providers "omp_get_max_threads" ~equal:String.equal
          |> Option.equal String.equal (Some preloaded)
          && List.exists providers ~f:(fun (symbol, path) ->
              List.mem [ "GOMP_parallel"; "__kmpc_fork_call" ] symbol ~equal:String.equal
              && not (String.equal path preloaded))));
  (* The static case, simulated: every entry point defined in the probe itself (forced into each
     translation unit), as a runtime linked into each kernel would be. No shared provider is named,
     and the identity stays concrete. *)
  in_leg
    ~leg:(Verdict.sub_leg openmp_cc ~when_:(lazy has_maps) ~on:"a host without /proc/self/maps")
    "with every OpenMP entry point defined in the probe itself, cc timing identity stays concrete \
     and names no provider"
    (fun label ->
      let dir = Stdlib.Filename.temp_dir "ocannl_openmp_static_" "" in
      let definitions = Stdlib.Filename.concat dir "definitions.h" in
      Stdio.Out_channel.write_all definitions
        ~data:
          "__attribute__((weak)) int omp_get_max_threads(void) { return 1; }\n\
           __attribute__((weak)) int omp_get_num_threads(void) { return 1; }\n\
           __attribute__((weak)) int omp_get_thread_num(void) { return 0; }\n\
           __attribute__((weak)) void GOMP_parallel(void) {}\n\
           __attribute__((weak)) void __kmpc_fork_call(void) {}\n";
      let identity, providers, probe_mapped =
        openmp_child
          ~compiler:
            (Context.Cc_backend.compiler_command ()
            ^ " -include " ^ Stdlib.Filename.quote definitions)
          ()
      in
      ignore (Stdlib.Sys.command ("rm -rf " ^ Stdlib.Filename.quote dir) : int);
      (* The population is the concrete identity carrying no provider field, from a child whose
         probe was built and loaded -- a fixture that failed to build must not pass; the probe's
         report must name no provider either. *)
      p_empty label providers
        ~over:
          (List.filter (Option.to_list identity) ~f:(fun i ->
               Option.equal Bool.equal probe_mapped (Some true)
               && (not (String.is_empty i.BI.device_signature))
               && Option.is_none (field_of i.toolchain_signature "openmp_runtime"))));
  let hip = Verdict.leg ~when_:(String.equal backend "hip") ~on:backend () in
  in_leg
    ~leg:
      (Verdict.sub_leg hip
         ~when_:(lazy (Stdlib.Sys.file_exists "/proc/sys/kernel/osrelease"))
         ~on:"a host without /proc/sys/kernel/osrelease")
    "HIP timing identity keys the running kernel's amdgpu driver release"
    (fun label ->
      p label
        (match field "driver" with
        | Some entries ->
            List.exists
              ([%of_sexp: (string * string) list] entries)
              ~f:(fun (key, value) ->
                String.equal key "kernel_release"
                && Option.equal String.equal (Some value)
                     (Utils.capability_file "/proc/sys/kernel/osrelease"))
        | None -> false));
  in_leg
    ~leg:(Verdict.sub_leg hip ~when_:(lazy has_maps) ~on:"a host without /proc/self/maps")
    "HIP timing identity stamps the HIP runtime library the loader mapped"
    (fun label ->
      p label
        (match field "libraries" with
        | Some entries ->
            List.exists
              ([%of_sexp: (string * string) list] entries)
              ~f:(fun (component, stamp) ->
                String.equal component "amdhip64"
                &&
                match String.rsplit2 stamp ~on:':' with
                | Some (rest, _) -> (
                    match String.rsplit2 rest ~on:':' with
                    | Some (path, _) -> mapped path
                    | None -> false)
                | None -> false)
        | None -> false));
  (* Whether hiprtc can list a compile's headers at all is asked of hiprtc directly, with a header
     of the test's own: comgr's compilation cache, or a toolchain ignoring the dependency options,
     leaves the digest absent by contract. *)
  let dependencies =
    Verdict.sub_leg hip
      ~when_:(lazy (Schedule_cache_hip.dependency_list_available ()))
      ~on:"a HIP toolchain that lists no compile's headers"
  in
  let header_count name =
    match field name with
    | Some (Sexp.List [ Sexp.Atom count; Sexp.Atom digest ]) when String.length digest = 32 ->
        Int.of_string_opt count
    | _ -> None
  in
  in_leg ~leg:dependencies "HIP timing identity digests hiprtc's header dependency list"
    (fun label -> p label (Option.is_some (header_count "headers")));
  (* Zero headers is a valid reading where hiprtc's built-in headers serve the prelude; with an SDK
     include tree on the search path, the prelude's headers come from disk. *)
  in_leg
    ~leg:
      (Verdict.sub_leg dependencies
         ~when_:
           (lazy
             (not
                (List.Assoc.find (Context.host_capabilities ()) "hip_include" ~equal:String.equal
                |> Option.equal String.equal (Some "none"))))
         ~on:"a host whose HIP SDK include tree is absent")
    "HIP timing identity digests the SDK headers hiprtc read from disk"
    (fun label -> p label (Option.exists (header_count "headers") ~f:(fun n -> n > 0)));
  in_leg
    ~leg:
      (Verdict.sub_leg dependencies
         ~when_:(lazy (Option.is_some limits.mma))
         ~on:"a HIP host that renders no rocWMMA")
    "HIP timing identity separately digests the headers a rocWMMA kernel reads"
    (fun label ->
      p label
        (match (header_count "headers", header_count "rocwmma_headers") with
        | Some scalar, Some tensorized -> tensorized > scalar
        | _ -> false));
  let canon = ref None in
  let _, _ =
    Context.compile
      ~lowered_transform:(fun opt ->
        canon := Some (SC.canonicalize ~static_indices:[] opt);
        [ opt ])
      ctx comp Ir.Indexing.Empty
  in
  let canon = Option.value_exn !canon in
  let fixture =
    {
      BI.device_signature = "model-A:sm80:memory320";
      toolchain_signature = Some (Sexp.Atom "driver-A:compiler-A");
    }
  in
  let identities =
    [
      fixture;
      { fixture with device_signature = "model-B:sm40:memory160" };
      { fixture with toolchain_signature = Some (Sexp.Atom "driver-B:compiler-A") };
      { fixture with toolchain_signature = Some (Sexp.Atom "driver-A:compiler-B") };
      { fixture with toolchain_signature = Some (Sexp.Atom "driver-A:compiler-A:runtime-B") };
      { fixture with toolchain_signature = Some (Sexp.Atom "driver-A:compiler-A:headers-B") };
    ]
  in
  let regime =
    SC.resolve_regime
      ~facts:(Context.backend_facts_of_name backend)
      ~limits ~capabilities ~backend ()
  in
  let key timing_identity = SC.cache_key ~timing_identity ~regime canon in
  let placement_key timing_identity = SC.placement_key ~timing_identity ~regime canon in
  (* gh-ocannl-2826: the key hashes a structured signature as the text the field carried before it
     was typed -- [Sexp.to_string]'s machine layout, the one every backend printed it in -- so a
     signature keys as that text's atom did, while a different driver build still separates it. *)
  let signature_key key build =
    key (Some { fixture with toolchain_signature = Some (signature (Some build)) })
  in
  let printed_key key build =
    key
      (Some
         {
           fixture with
           toolchain_signature = Some (Sexp.Atom (Sexp.to_string (signature (Some build))));
         })
  in
  p_all "a structured toolchain signature gives the schedule and placement keys of its printed text"
    [ key; placement_key ] ~f:(fun key ->
      match
        (signature_key key procfs_build, printed_key key procfs_build, signature_key key "620.70.06")
      with
      | Some structured, Some printed, Some other ->
          String.equal structured printed && not (String.equal structured other)
      | _ -> false);
  (* The claim above compares two keys of one encoder, which an encoder quoting the rendered text
     once more would still pass. The key bytes themselves, this procfs fixture's among them, are
     pinned where key continuity is owned: [schedule_cache_key_continuity]'s [cuda] and [hip]
     profiles. *)
  p_pairwise_distinct
    "device, driver, compiler, runtime and header changes independently separate schedule keys"
    (List.map identities ~f:(fun i -> Option.value_exn (key (Some i))))
    ~equal:String.equal ~to_string:Fn.id;
  p_pairwise_distinct
    "device, driver, compiler, runtime and header changes independently separate placement keys"
    (List.map identities ~f:(fun i -> Option.value_exn (placement_key (Some i))))
    ~equal:String.equal ~to_string:Fn.id;
  p "unavailable identity produces no key for either store"
    (Option.is_none (key None) && Option.is_none (placement_key None));
  (* gh-ocannl-1026: the values, not only the fields, through the normal identity path. A header
     forced into every HIP compile is edited between lookups: rewritten under the same path, length
     and mtime, then restored; made to include a header from the later of two [-I] directories,
     which is then rewritten in place; shadowed by a header installed in the earlier one; and
     finally made to include, under [__has_include], a header installed afterwards. *)
  let edits =
    lazy
      (let dir = Stdlib.Filename.temp_dir "ocannl_identity_probe_" "" in
       let early = Stdlib.Filename.concat dir "early"
       and late = Stdlib.Filename.concat dir "late" in
       Unix.mkdir early 0o755;
       Unix.mkdir late 0o755;
       let forced = Stdlib.Filename.concat dir "forced.h" in
       let detail = Stdlib.Filename.concat late "ocannl_probe_detail.h" in
       let shadow = Stdlib.Filename.concat early "ocannl_probe_detail.h" in
       let optional = Stdlib.Filename.concat late "ocannl_probe_optional.h" in
       let write ?(keep_mtime = false) path data =
         let stamp = if keep_mtime then Some (Unix.stat path) else None in
         Stdio.Out_channel.write_all path ~data;
         Option.iter stamp ~f:(fun { Unix.st_atime; st_mtime; _ } ->
             Unix.utimes path st_atime st_mtime)
       in
       write forced "#define PROBE_VALUE 1\n";
       write detail "#define PROBE_DETAIL 1\n";
       Utils.state_config ~key:"hip_extra_compile_options"
         ~data:(String.concat ~sep:" " [ "-I" ^ early; "-I" ^ late; "-include"; forced ]);
       let snapshot () =
         let identity = Context.timing_identity ctx in
         let signature = Option.bind identity ~f:(fun i -> i.toolchain_signature) in
         ( (key identity, placement_key identity),
           (field_of signature "headers", field_of signature "rocwmma_headers") )
       in
       let original = snapshot () in
       write ~keep_mtime:true forced "#define PROBE_VALUE 2\n";
       let replaced = snapshot () in
       write ~keep_mtime:true forced "#define PROBE_VALUE 1\n";
       let restored = snapshot () in
       write forced "#include <ocannl_probe_detail.h>\n";
       let included = snapshot () in
       write ~keep_mtime:true detail "#define PROBE_DETAIL 2\n";
       let detail_edited = snapshot () in
       write shadow "#define PROBE_DETAIL 3\n";
       let shadowed = snapshot () in
       write forced
         "#include <ocannl_probe_detail.h>\n\
          #if __has_include(<ocannl_probe_optional.h>)\n\
          #include <ocannl_probe_optional.h>\n\
          #endif\n";
       let optional_absent = snapshot () in
       write optional "#define PROBE_OPTIONAL 1\n";
       let optional_present = snapshot () in
       (* Code compiled before a header change must not be reused after the identity saw it: warm
          the kernel code cache, rewrite a selected header in place, look the identity up, and
          compile the same computation again. *)
       let compiled () =
         snd
           (Ir.Compile_cost.with_census (fun () ->
                ignore (Context.compile (Context.auto ()) comp Ir.Indexing.Empty)))
       in
       ignore (compiled () : Ir.Compile_cost.t);
       let reused = compiled () in
       write ~keep_mtime:true optional "#define PROBE_OPTIONAL 2\n";
       ignore (Context.timing_identity ctx : BI.timing_identity option);
       let recompiled = compiled () in
       (* A dependency lost: the forced header removed, and a lookup records it unavailable. A cold
          compile now rejects the missing input, so the next compile must not reuse code built with
          it: it either refuses or compiles every kernel. *)
       Stdlib.Sys.remove forced;
       ignore (Context.timing_identity ctx : BI.timing_identity option);
       let after_loss = match compiled () with cost -> Some cost | exception _ -> None in
       Utils.unstate_config "hip_extra_compile_options";
       List.iter [ optional; shadow; detail ] ~f:Stdlib.Sys.remove;
       List.iter [ early; late; dir ] ~f:Unix.rmdir;
       ( original,
         replaced,
         restored,
         included,
         detail_edited,
         shadowed,
         (optional_absent, optional_present),
         (reused, recompiled),
         after_loss ))
  in
  let keys_moved ((s1, p1), _) ((s2, p2), _) =
    Option.is_some s1 && Option.is_some p1
    && (not (Option.equal String.equal s1 s2))
    && not (Option.equal String.equal p1 p2)
  in
  in_leg ~leg:dependencies
    "a HIP header replaced under its path, size and mtime moves both store keys and each header \
     digest, and restoring it restores them" (fun label ->
      let original, replaced, restored, _, _, _, _, _, _ = Lazy.force edits in
      let (_, (headers, rocwmma)), (_, (headers', rocwmma')) = (original, replaced) in
      let digest_moved a b =
        Option.is_some a && Option.is_some b && not (Option.equal Sexp.equal a b)
      in
      p label
        (keys_moved original replaced && digest_moved headers headers'
        && (if Option.is_some limits.mma then digest_moved rocwmma rocwmma'
            else Option.is_none rocwmma && Option.is_none rocwmma')
        (* Strings and sexps all the way down: structural equality is the intended one. *)
        && Poly.equal original restored));
  in_leg ~leg:dependencies
    "a HIP header newly included by an edited one, then rewritten in place, moves both store keys \
     each time" (fun label ->
      let _, _, restored, included, detail_edited, _, _, _, _ = Lazy.force edits in
      p label (keys_moved restored included && keys_moved included detail_edited));
  in_leg ~leg:dependencies
    "a HIP header installed earlier on the include path, shadowing the one read, moves both store \
     keys" (fun label ->
      let _, _, _, _, detail_edited, shadowed, _, _, _ = Lazy.force edits in
      p label (keys_moved detail_edited shadowed));
  in_leg ~leg:dependencies
    "a HIP header that an include probe newly finds installed moves both store keys" (fun label ->
      let _, _, _, _, _, _, (absent, present), _, _ = Lazy.force edits in
      p label (keys_moved absent present));
  in_leg ~leg:dependencies
    "after an identity lookup sees a selected header change, the same computation recompiles \
     instead of reusing the code compiled before" (fun label ->
      let _, _, _, _, _, _, _, ((reused : Ir.Compile_cost.t), (recompiled : Ir.Compile_cost.t)), _ =
        Lazy.force edits
      in
      p label
        (reused.kernels > 0 && reused.kernels_compiled = 0
        && recompiled.kernels = reused.kernels
        && recompiled.kernels_compiled = recompiled.kernels));
  (* The ordinary-compile-then-search sequence, headers unchanged: code an ordinary compile cached
     before a lookup is not reused after it, so a search never times code built against headers its
     identity did not observe. *)
  in_leg ~leg:hip
    "after any identity lookup, the same computation recompiles instead of reusing code compiled \
     before it" (fun label ->
      let compiled () =
        snd
          (Ir.Compile_cost.with_census (fun () ->
               ignore (Context.compile (Context.auto ()) comp Ir.Indexing.Empty)))
      in
      ignore (compiled () : Ir.Compile_cost.t);
      let reused = compiled () in
      ignore (Context.timing_identity ctx : BI.timing_identity option);
      let after_lookup = compiled () in
      p label
        (reused.kernels > 0 && reused.kernels_compiled = 0
        && after_lookup.kernels = reused.kernels
        && after_lookup.kernels_compiled = after_lookup.kernels));
  in_leg ~leg:dependencies
    "after an identity lookup sees a selected header go missing, the same computation does not \
     reuse the code compiled with it" (fun label ->
      let _, _, _, _, _, _, _, _, (after_loss : Ir.Compile_cost.t option) = Lazy.force edits in
      p label
        (match after_loss with
        | None -> true
        | Some cost -> cost.kernels > 0 && cost.kernels_compiled = cost.kernels));
  (* A fresh process with a test-owned SDK tree -- the installed HIP headers linked in, and a
     writable copy of rocWMMA, which only a tensorized compile reads -- reached through
     [LOCALAPPDATA/hip_path_link], the backend's first SDK candidate. Not [HIP_PATH]: with it set,
     hiprtc reads the installed headers ahead of an [-I] copy (its dependency list says so). The
     child looks up its first identity on two domains at once, then edits a rocWMMA header in place
     (same length and mtime) and looks up again. *)
  (* The directory a [Utils.capability_dir] record locates: before its [=>] resolution, its [#]
     digest or its [(missing:...)] list; [none] locates nothing. *)
  let located_capability name =
    List.Assoc.find (Context.host_capabilities ()) name ~equal:String.equal
    |> Option.bind ~f:(fun record ->
        if String.equal record "none" then None
        else
          Some
            (List.fold [ "=>"; "#"; "(missing:" ] ~init:record ~f:(fun located pattern ->
                 match String.substr_index located ~pattern with
                 | Some i -> String.prefix located i
                 | None -> located)))
  in
  (* rocWMMA is copied, and edited by the child, only where it lives in the SDK tree: elsewhere
     ([ROCWMMA_PATH]) or absent, the child still makes its first lookups. *)
  let rocwmma_in_sdk =
    lazy
      (Option.is_some (located_capability "hip_include")
      && Option.equal String.equal
           (located_capability "hip_include")
           (located_capability "rocwmma_include"))
  in
  let hip_tree =
    lazy
      (let root = Stdlib.Filename.temp_dir "ocannl_sdk_tree_" "" in
       let link = Stdlib.Filename.concat root "hip_path_link" in
       let include_dir = Stdlib.Filename.concat link "include" in
       let sdk = Option.value_exn (located_capability "hip_include") in
       Unix.mkdir link 0o755;
       Unix.mkdir include_dir 0o755;
       Unix.symlink (Stdlib.Filename.concat sdk "hip") (Stdlib.Filename.concat include_dir "hip");
       (* Materialized file by file, each a fresh owner-writable regular file holding the installed
          one's bytes: no link into the installed tree, nor a read-only mode, is carried over, so
          the edits below cannot reach the SDK. *)
       let copy = Stdlib.Filename.concat include_dir "rocwmma" in
       let rec materialize ~src ~dst =
         if Stdlib.Sys.is_directory src then (
           Unix.mkdir dst 0o755;
           Array.iter (Stdlib.Sys.readdir src) ~f:(fun name ->
               materialize ~src:(Stdlib.Filename.concat src name)
                 ~dst:(Stdlib.Filename.concat dst name)))
         else Stdio.Out_channel.write_all dst ~data:(Stdio.In_channel.read_all src)
       in
       let copied =
         Lazy.force rocwmma_in_sdk
         &&
         match materialize ~src:(Stdlib.Filename.concat sdk "rocwmma") ~dst:copy with
         | () -> true
         | exception (Stdlib.Sys_error _ | Unix.Unix_error _) -> false
       in
       if copied then
         Stdio.Out_channel.with_file ~append:true
           (Stdlib.Filename.concat include_dir "rocwmma/rocwmma.hpp") ~f:(fun oc ->
             Stdio.Out_channel.output_string oc "\n// ocannl-probe-A\n");
       let installed = Stdlib.Filename.concat sdk "rocwmma/rocwmma.hpp" in
       let installed_digest () =
         try Some (Stdlib.Digest.file installed) with Stdlib.Sys_error _ -> None
       in
       let before = installed_digest () in
       let identities =
         child_identities ~unset:[ "HIP_PATH"; "ROCWMMA_PATH" ]
           ~env:[ ("LOCALAPPDATA", root) ]
           "hip-tree"
       in
       let installed_unchanged = Option.equal Stdlib.Digest.equal before (installed_digest ()) in
       ignore (Stdlib.Sys.command ("rm -rf " ^ Stdlib.Filename.quote root) : int);
       (identities, installed_unchanged))
  in
  in_leg
    ~leg:
      (Verdict.sub_leg hip
         ~when_:(lazy (Option.is_some (located_capability "hip_include")))
         ~on:"a HIP host without an SDK include tree")
    "a fresh process's first HIP identity lookups, made at once, agree"
    (fun label ->
      p label
        (match fst (Lazy.force hip_tree) with
        | Some first :: Some second :: _ -> BI.equal_timing_identity first second
        | _ -> false));
  in_leg
    ~leg:
      (Verdict.sub_leg dependencies
         ~when_:(lazy (Option.is_some limits.mma && Lazy.force rocwmma_in_sdk))
         ~on:"a HIP host that renders no rocWMMA from its SDK tree")
    "a rocWMMA-only header edited in a copy moves the rocWMMA digest and both store keys, not the \
     scalar digest or the installed header"
    (fun label ->
      p label
        (match Lazy.force hip_tree with
        | [ Some before; _; Some after ], installed_unchanged ->
            installed_unchanged
            &&
            let digest (identity : BI.timing_identity) name =
              field_of identity.toolchain_signature name
            in
            Option.is_some (digest before "rocwmma_headers")
            && Option.is_some (digest after "rocwmma_headers")
            && (not
                  (Option.equal Sexp.equal (digest before "rocwmma_headers")
                     (digest after "rocwmma_headers")))
            && Option.is_some (digest before "headers")
            && Option.equal Sexp.equal (digest before "headers") (digest after "headers")
            && keys_moved
                 ((key (Some before), placement_key (Some before)), ())
                 ((key (Some after), placement_key (Some after)), ())
        | _ -> false));
  let entry = schedule_entry canon backend in
  let placement =
    {
      SC.version = SC.Version.number SC.placement_entry_version;
      backend = SC.regime_backend regime;
      numerics = SC.regime_numerics regime;
      codegen = SC.regime_codegen regime;
      objective = SC.regime_objective regime;
      problem_digest = SC.digest canon;
      decision = SC.Materialize_all;
      outcome_digest = SC.digest canon;
      shipped_ms = 1.;
      arm_a_ms = 2.;
      arm_b_ms = 1.;
      call_budget_stopped_flips = false;
    }
  in
  let valid_key = key (Some fixture) and valid_placement = placement_key (Some fixture) in
  let lock_hits = ref 0 in
  let probe f =
    FI.with_callback (function FI.Schedule_cache_before_lock -> Int.incr lock_hits | _ -> ()) ~f
  in
  probe (fun () ->
      SC.store ~dir:cache_dir ~key:valid_key entry;
      SC.store_placements ~dir:cache_dir ~key:valid_placement placement);
  p "concrete identities reach both stores' lock boundary" (!lock_hits = 2);
  p "concrete identity round-trips a schedule entry"
    (Option.value_map (SC.lookup ~dir:cache_dir ~key:valid_key) ~default:false ~f:(fun e ->
         String.equal e.source_digest entry.source_digest));
  p "concrete identity round-trips a placement entry"
    (Option.value_map (SC.lookup_placements ~dir:cache_dir ~key:valid_placement) ~default:false
       ~f:(fun e -> SC.equal_placement_decision e.decision placement.decision));
  (* The prior formats miss: version 3 lacked Metal's untuned split floor, and version 4 lacked
     [call_budget_stopped_flips] (gh-ocannl-2874). *)
  SC.store_placements ~dir:cache_dir ~key:valid_placement { placement with version = 3 };
  p "placement decisions from before the Metal split floor miss"
    (Option.is_none (SC.lookup_placements ~dir:cache_dir ~key:valid_placement));
  SC.store_placements ~dir:cache_dir ~key:valid_placement { placement with version = 4 };
  p "placement decisions from before call_budget_stopped_flips miss"
    (Option.is_none (SC.lookup_placements ~dir:cache_dir ~key:valid_placement));
  SC.store_placements ~dir:cache_dir ~key:valid_placement placement;
  let device_only = Some { fixture with toolchain_signature = None } in
  let device_key = key device_only and device_placement_key = placement_key device_only in
  SC.store ~dir:cache_dir ~key:device_key entry;
  SC.store_placements ~dir:cache_dir ~key:device_placement_key placement;
  p "absent toolchain metadata preserves schedule persistence"
    (Option.is_some (SC.lookup ~dir:cache_dir ~key:device_key));
  p "absent toolchain metadata preserves placement persistence"
    (Option.is_some (SC.lookup_placements ~dir:cache_dir ~key:device_placement_key));
  let stamp = Stdlib.Filename.concat cache_dir SC.regime_stamp_filename in
  Stdio.Out_channel.write_all stamp ~data:"0\n";
  let snapshot () =
    Stdlib.Sys.readdir cache_dir |> Array.to_list |> List.sort ~compare:String.compare
    |> List.map ~f:(fun f -> (f, Stdio.In_channel.read_all (Stdlib.Filename.concat cache_dir f)))
  in
  let before = snapshot () in
  lock_hits := 0;
  probe (fun () ->
      SC.store ~dir:cache_dir ~key:(key None) entry;
      SC.store ~dir:absent_cache_dir ~key:(key None) entry;
      SC.store_placements ~dir:cache_dir ~key:(placement_key None) placement;
      SC.store_placements ~dir:absent_cache_dir ~key:(placement_key None) placement;
      p_none "unavailable identity never reads a schedule, even from a populated store"
        [
          SC.lookup ~dir:cache_dir ~key:(key None); SC.lookup ~dir:absent_cache_dir ~key:(key None);
        ]
        ~f:Option.is_some;
      p_none "unavailable identity never reads a placement, even from a populated store"
        [
          SC.lookup_placements ~dir:cache_dir ~key:(placement_key None);
          SC.lookup_placements ~dir:absent_cache_dir ~key:(placement_key None);
        ]
        ~f:Option.is_some);
  p "unavailable identity never reaches the cache lock" (!lock_hits = 0);
  p "unavailable identity creates no directory or lock"
    (not (Stdlib.Sys.file_exists absent_cache_dir));
  p "unavailable identity neither writes entries nor advances or sweeps a stale regime"
    (List.equal
       (fun (name_a, contents_a) (name_b, contents_b) ->
         String.equal name_a name_b && String.equal contents_a contents_b)
       before (snapshot ()));
  clean cache_dir;
  let reports = ref [] in
  let run () =
    let ctx, routine =
      tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
        ~report:(fun r -> reports := r :: !reports)
        (Context.auto ()) comp Ir.Indexing.Empty
    in
    let ctx = Context.run ctx routine in
    Context.get_values ctx y.Tensor.value
  in
  let (first, second), cache_io =
    SC.recording_cache_io (fun () ->
        let first = run () in
        (first, run ()))
  in
  p_all2 "the cold routine computes the reference" first [| 2.; 4.; 6.; 8. |] ~f:Float.equal;
  p_all2 "the second routine computes the reference" second first ~f:Float.equal;
  let second_report, first_report =
    match !reports with [ b; a ] -> (b, a) | _ -> failwith "two reports"
  in
  let replayed =
    match second_report.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false
  in
  let no_identity =
    Verdict.leg ~aggregation:`Environment ~when_:(Option.is_none identity)
      ~on:(backend ^ " with a device timing identity")
      ()
  in
  in_leg ~leg:no_identity "runtime replay requires a concrete device identity" (fun label ->
      p label (not replayed));
  in_leg ~leg:no_identity "unavailable identity leaves the runtime store absent" (fun label ->
      p label (not (Stdlib.Sys.file_exists cache_dir)));
  in_leg ~leg:no_identity "unavailable identity bypasses runtime cache I/O" (fun label ->
      p_empty label ~over:[ first; second ] cache_io);
  p "the identity is stable across allocation, execution and replay"
    (Option.equal BI.equal_timing_identity identity (timing_identity ctx));
  if Option.is_some identity && first_report.Autotune.timings_contended > 0 then
    skipped ~aggregation:`Environment ~backend
      "a complete cold search replays on the same concrete device"
  else
    Cache_plant.unless_unkeyed ~identity:(Option.is_some identity)
      "a complete cold search replays on the same concrete device" replayed
