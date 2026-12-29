(* gh-ocannl-2793, gh-ocannl-2850: a Ctrl-C during a cc compile, probe or post-failure diagnosis
   propagates, leaving no compiler running, no non-OpenMP loaded handle unclosed, and no temporary
   behind.

   In-process sweeps (in a private temp directory): - Single-unit and split multi-unit
   whole-pipeline sweeps over every sampled allocation of [compile_source] and the steps of
   [c_compile_and_load] (the module [Cc_compile.Compile_steps]), proving temp-file ownership from
   source creation through library load (sources, objects, logs, and the linked library). On POSIX,
   where [unlink] succeeds while a library is still mapped, a C constructor/destructor witness also
   verifies every interrupted single-unit compile after [Dl.dlopen] calls [Dl.dlclose]. - Split
   multi-unit sweeps at every sampled allocation inside [Unix.open_process_out] (a compiler
   starting) and [Unix.close_process_out] (one being reaped), proving every started compiler is
   reaped and no temporary file is left behind.

   Fresh-process sweeps (one child process per sampled allocation, via [Interrupt_sweep.run_fresh]):
   - Process-lifetime lazy cc probes ([probe_cache_dir], [probe_compiles], [target_fingerprint] dump
   and read separately, [cpu_model]/[timing_identity], and [probe_openmp_provider] separately with
   parent-side post-exit cleanliness for Windows DLL lifetime). - [cached_probe] from its caller:
   stale-staging cleanup, miss + publish, distinguishable cache hit, and refused publish on enforced
   read-only directories. - Failed-compile log read and post-failure toolchain diagnosis
   ([probe_kernel_toolchain]).

   The boundary: a [Break] inside [Unix.open_process_out] after it has started the process and
   before it returns the channel leaves a compiler nothing outside the standard library knows of. A
   run interrupted there may leave that process and the files it writes, and is not counted against
   the split-compile cleanliness claim (the count goes to stderr).

   Off Unix a compile is one unit ([cc_compile_jobs] is always 1 there), so the split sweeps are
   gated off Windows. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Sweep = Interrupt_sweep
module Cc_backend = Context.Cc_backend

let split_leg =
  Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32)
    ~on:"windows (a cc compile is one translation unit)" ()

let posix_load_witness_leg =
  Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32)
    ~on:"windows (unclosed DLL prevents deletion, enforced by the file cleanliness claim)"
    ()

let probe_cache_dir_for_temp_dir dir =
  Stdlib.Filename.concat dir (Printf.sprintf "ocannl_cc_probes_%d" (Unix.getuid ()))

let cached_hit_sentinel = "ocannl_cached_probe_hit_sentinel_gh2850"

let stale_staging_name =
  "stale_probe" ^ Utils.Atomic_file.staging_infix ^ "00000001.00000002.0000000000000003"

let snapshot directory =
  Stdlib.Sys.readdir directory |> Array.to_list |> List.sort ~compare:String.compare

(* No child of this process is left running or unreaped. *)
let no_children () =
  match Unix.waitpid [ Unix.WNOHANG ] (-1) with
  | exception Unix.Unix_error (Unix.ECHILD, _, _) -> true
  | _ -> false

(* Prefix of [frames] strictly inside (above) the first frame containing [substr]. *)
let rec before_frame substr = function
  | [] -> None
  | f :: rest ->
      if String.is_substring f ~substring:substr then Some []
      else Option.map (before_frame substr rest) ~f:(fun acc -> f :: acc)

let make_temp_dir_clean () =
  let dir = Stdlib.Filename.get_temp_dir_name () in
  let before = if Stdlib.Sys.file_exists dir then snapshot dir else [] in
  fun ~fired_at:_ ->
    let after = if Stdlib.Sys.file_exists dir then snapshot dir else [] in
    List.equal String.equal before after

let make_failed_compile_case ~within =
  let ctx = Context.cpu () in
  let x = TDSL.range 4 in
  let%op y = x + 1. in
  let comp = Train.forward y in
  let after = make_temp_dir_clean () in
  let uninterrupted = function
    | Error (Utils.User_error msg) ->
        String.is_substring msg ~substring:"cc_backend_compiler_command"
    | Ok () | Error _ -> false
  in
  Sweep.fresh_case ~within ~after ~uninterrupted (fun () ->
      ignore
        (Context.compile ~name:"irq_fail_probe" ctx comp Ir.Indexing.Empty
          : Context.t * Context.routine))

(* One innermost frame name per case: a name that matches no allocation leaves its own case without
   a point, which [Sweep.fresh_escapes] refuses. *)
let timing_identity_case ~frame_name =
  let after = make_temp_dir_clean () in
  let within = function
    | frame :: _ -> String.is_substring frame ~substring:frame_name
    | [] -> false
  in
  Sweep.fresh_case ~within ~after ~uninterrupted:Result.is_ok (fun () ->
      match Cc_backend.timing_identity () with
      | Some _ -> ()
      | None -> failwith "timing_identity returned None")

(* [Atomic_file]'s functions that allocate in a publication, each swept by a case of its own. A
   refused publication never reaches [publish_staged]. *)
let publish_frames = [ "write_all"; "open_staging"; "publish_staged" ]
let publish_refused_frames = [ "write_all"; "open_staging" ]
let publish_case ~case frame = case ^ ":" ^ frame

let fresh_cases : (string * (unit -> Sweep.fresh_case)) list =
  (* A frame of any of the cc backend's modules, all of them [Backends]'s. *)
  let cc_frame = String.is_substring ~substring:"Backends__Cc_" in
  let in_cached_probe_read frames =
    match before_frame "Cc_toolchain.cached_probe" frames with
    | None -> false
    | Some [] -> false
    | Some (frame :: _ as inner) ->
        (not (List.exists inner ~f:cc_frame))
        && (not (List.exists inner ~f:(fun f -> String.is_substring f ~substring:"Atomic_file")))
        && (String.is_substring frame ~substring:"Stdio__In_channel"
           || String.is_substring frame ~substring:"Stdlib__In_channel"
           || String.is_substring frame ~substring:"Stdlib__Buffer"
           || String.is_substring frame ~substring:"Stdlib__Bytes"
           || String.is_substring frame ~substring:"Base__String"
           || String.is_substring frame ~substring:"Stdlib__String"
           || String.is_substring frame ~substring:"Stdlib__Stdlib")
  in
  (* The allocations [cached_probe] makes in one function of [Atomic_file]. One function per case: a
     stale name empties its case, where in a list it would only thin the sweep. *)
  let in_cached_probe_atomic_file name frames =
    match before_frame "Cc_toolchain.cached_probe" frames with
    | None -> false
    | Some [] -> false
    | Some (frame :: _ as inner) ->
        (not (List.exists inner ~f:cc_frame))
        && String.is_substring frame ~substring:("Utils__Atomic_file." ^ name)
  in
  let has_published_probe_entry probe_dir =
    if not (Stdlib.Sys.file_exists probe_dir && Stdlib.Sys.is_directory probe_dir) then false
    else
      let entries =
        Stdlib.Sys.readdir probe_dir |> Array.to_list
        |> List.filter ~f:(fun name -> not (Utils.Atomic_file.is_staging_file name))
      in
      match entries with
      | [ entry ] -> (
          let data = Stdio.In_channel.read_all (Stdlib.Filename.concat probe_dir entry) in
          match String.lsplit2 data ~on:'\n' with
          | Some (marker, value) -> (not (String.is_empty marker)) && not (String.is_empty value)
          | None -> false)
      | _ -> false
  in
  (* Structural lookup of the [(openmp_runtime ((sym path digest) ...))] field in a cc toolchain
     signature (matching [schedule_cache_device.ml:field_of]), never a raw substring check. *)
  let openmp_providers_of = function
    | Some (Sexp.List fields) -> (
        match
          List.find_map fields ~f:(function
            | Sexp.List [ Sexp.Atom "openmp_runtime"; Sexp.List entries ] -> Some entries
            | _ -> None)
        with
        | Some entries -> not (List.is_empty entries)
        | None -> false)
    | _ -> false
  in
  let has_openmp_providers () =
    match Cc_backend.timing_identity () with
    | Some { Ir.Backend_intf.toolchain_signature; _ } -> openmp_providers_of toolchain_signature
    | None -> false
  in
  [
    ( "probe-cache-dir",
      fun () ->
        let within frames =
          List.exists frames ~f:(fun f -> String.is_substring f ~substring:"probe_cache_dir")
        in
        Sweep.fresh_case ~within ~uninterrupted:Result.is_ok (fun () ->
            ignore (Cc_backend.compiler_command () : string)) );
    ( "cached-probe-cleanup-stale",
      fun () ->
        let probe_dir = probe_cache_dir_for_temp_dir (Stdlib.Filename.get_temp_dir_name ()) in
        let stale_path = Stdlib.Filename.concat probe_dir stale_staging_name in
        let uninterrupted outcome =
          Result.is_ok outcome && not (Stdlib.Sys.file_exists stale_path)
        in
        Sweep.fresh_case ~within:(in_cached_probe_atomic_file "sweep") ~uninterrupted (fun () ->
            ignore (Cc_backend.compiler_command () : string)) );
    ( "cached-probe-warm",
      fun () ->
        let probe_dir = probe_cache_dir_for_temp_dir (Stdlib.Filename.get_temp_dir_name ()) in
        let uninterrupted outcome = Result.is_ok outcome && has_published_probe_entry probe_dir in
        Sweep.fresh_case
          ~within:(fun _ -> false)
          ~uninterrupted
          (fun () -> ignore (Cc_backend.compiler_command () : string)) );
    ( "cached-probe-hit",
      fun () ->
        let returned = ref "" in
        let uninterrupted outcome =
          Result.is_ok outcome && String.equal !returned cached_hit_sentinel
        in
        Sweep.fresh_case ~within:in_cached_probe_read ~uninterrupted (fun () ->
            returned := Cc_backend.compiler_command ()) );
    ( "probe-compiles",
      fun () ->
        let after = make_temp_dir_clean () in
        let within frames =
          match before_frame "Cc_toolchain.probe_compiles" frames with
          | None -> false
          | Some [] -> true
          | Some (frame :: _) ->
              String.is_substring frame ~substring:"Stdio__Out_channel"
              || String.is_substring frame ~substring:"Stdlib__Filename"
              || String.is_substring frame ~substring:"Stdlib__Printf"
        in
        Sweep.fresh_case ~within ~after ~uninterrupted:Result.is_ok (fun () ->
            ignore (Cc_backend.kernel_compiler_flags () : string)) );
    ( "target-fingerprint-dump",
      fun () ->
        let after = make_temp_dir_clean () in
        let tag = ref "" in
        let within frames =
          match before_frame "Cc_identity.target_fingerprint" frames with
          | None -> false
          | Some [] -> false
          | Some (frame :: _) ->
              String.is_substring frame ~substring:"Stdio__Out_channel"
              || String.is_substring frame ~substring:"Stdlib__Out_channel"
              || String.is_substring frame ~substring:"Stdlib__Printf"
              || String.is_substring frame ~substring:"Stdlib__Filename"
        in
        let uninterrupted outcome =
          let fallback_tag =
            Cc_backend.codegen_tag
              ~probes:{ Cc_backend.no_probes with target_fp = Some "no-target-fingerprint" }
              ()
          in
          Result.is_ok outcome && not (String.equal !tag fallback_tag)
        in
        Sweep.fresh_case ~within ~after ~uninterrupted (fun () -> tag := Cc_backend.codegen_tag ())
    );
    ( "target-fingerprint-read",
      fun () ->
        let after = make_temp_dir_clean () in
        let tag = ref "" in
        let within frames =
          match before_frame "Cc_identity.target_fingerprint" frames with
          | None -> false
          | Some [] -> false
          | Some (frame :: _) ->
              String.is_substring frame ~substring:"Stdio__In_channel"
              || String.is_substring frame ~substring:"Stdlib__In_channel"
              || String.is_substring frame ~substring:"Stdlib__Digest"
        in
        let uninterrupted outcome =
          let fallback_tag =
            Cc_backend.codegen_tag
              ~probes:{ Cc_backend.no_probes with target_fp = Some "no-target-fingerprint" }
              ()
          in
          Result.is_ok outcome && not (String.equal !tag fallback_tag)
        in
        Sweep.fresh_case ~within ~after ~uninterrupted (fun () -> tag := Cc_backend.codegen_tag ())
    );
    ("timing-identity-cpu-model", fun () -> timing_identity_case ~frame_name:"Cc_identity.cpu_model");
    ("timing-identity", fun () -> timing_identity_case ~frame_name:"Cc_identity.timing_identity");
    ( "probe-openmp-provider-outer",
      fun () ->
        let concrete = ref false in
        let within frames =
          match before_frame "Cc_identity.probe_openmp_provider" frames with
          | None -> false
          | Some [] -> true
          | Some (frame :: _) ->
              String.is_substring frame ~substring:"Stdio__Out_channel"
              || String.is_substring frame ~substring:"Stdlib__Printf"
              || String.is_substring frame ~substring:"Stdlib__Filename"
        in
        Sweep.fresh_case ~within
          ~uninterrupted:(fun outcome -> Result.is_ok outcome && !concrete)
          (fun () -> concrete := Option.is_some (Cc_backend.timing_identity ())) );
    ( "probe-openmp-provider-digest",
      fun () ->
        let observed = ref false in
        let within frames =
          match before_frame "Cc_identity.probe_openmp_provider" frames with
          | None -> false
          | Some [] -> false
          | Some (frame :: _ as inner) ->
              String.is_substring frame ~substring:"Stdlib__In_channel"
              || List.exists inner ~f:(fun f -> String.is_substring f ~substring:"Stdlib__Digest")
        in
        Sweep.fresh_case ~within
          ~uninterrupted:(fun outcome -> Result.is_ok outcome && !observed)
          (fun () -> observed := has_openmp_providers ()) );
    ( "failed-compile-log-read",
      fun () ->
        let within frames =
          match before_frame "Cc_compile.Compile_steps.classify_failure" frames with
          | None -> false
          | Some (frame :: _) ->
              String.is_substring frame ~substring:"Stdio__In_channel"
              || String.is_substring frame ~substring:"Stdlib__In_channel"
          | Some [] -> false
        in
        make_failed_compile_case ~within );
    ( "post-failure-diagnosis",
      fun () ->
        let within frames =
          match before_frame "Cc_compile.probe_kernel_toolchain" frames with
          | None -> false
          | Some [] -> true
          | Some (frame :: _) ->
              String.is_substring frame ~substring:"Stdio__In_channel"
              || String.is_substring frame ~substring:"Stdlib__In_channel"
        in
        make_failed_compile_case ~within );
  ]
  @ List.map publish_frames ~f:(fun name ->
      ( publish_case ~case:"cached-probe-miss-publish" name,
        fun () ->
          let probe_dir = probe_cache_dir_for_temp_dir (Stdlib.Filename.get_temp_dir_name ()) in
          let uninterrupted outcome = Result.is_ok outcome && has_published_probe_entry probe_dir in
          Sweep.fresh_case ~within:(in_cached_probe_atomic_file name) ~uninterrupted (fun () ->
              ignore (Cc_backend.compiler_command () : string)) ))
  @ List.map publish_refused_frames ~f:(fun name ->
      ( publish_case ~case:"cached-probe-publish-refused" name,
        fun () ->
          let probe_dir = probe_cache_dir_for_temp_dir (Stdlib.Filename.get_temp_dir_name ()) in
          (* Verify publication was genuinely refused (the directory remains empty) rather than
             succeeding under root/CAP_DAC_OVERRIDE. *)
          let uninterrupted outcome =
            Result.is_ok outcome && Stdlib.Sys.file_exists probe_dir
            && Array.is_empty (Stdlib.Sys.readdir probe_dir)
          in
          Sweep.fresh_case ~within:(in_cached_probe_atomic_file name) ~uninterrupted (fun () ->
              ignore (Cc_backend.compiler_command () : string)) ))

let openmp_linkage_probe_tag = "probe-shared-openmp-linkage"

let openmp_linkage_fixture_source =
  {|#if defined(_WIN32)
#include <windows.h>
__declspec(dllimport) int omp_get_max_threads(void);
int ocannl_has_shared_openmp(void) {
  static char path[32768];
  const DWORD flags =
      GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
  HMODULE provider = NULL, self = NULL;
  if (!GetModuleHandleExA(flags, (LPCSTR)(void *)&ocannl_has_shared_openmp, &self)) return -1;
  if (!GetModuleHandleExA(flags, (LPCSTR)(void *)&omp_get_max_threads, &provider)) return -1;
  if (provider == self) return 0;
  DWORD length = GetModuleFileNameA(provider, path, sizeof path);
  return length > 0 && length < sizeof path ? 1 : -1;
}
#else
#define _GNU_SOURCE
#include <dlfcn.h>
int omp_get_max_threads(void);
int omp_get_num_threads(void);
int omp_get_thread_num(void);
extern void GOMP_parallel(void) __attribute__((weak));
extern void __kmpc_fork_call(void) __attribute__((weak));
int ocannl_has_shared_openmp(void) {
  void *addrs[] = {
    (void *)&omp_get_max_threads,
    (void *)&omp_get_num_threads,
    (void *)&omp_get_thread_num,
    (void *)&GOMP_parallel,
    (void *)&__kmpc_fork_call,
  };
  Dl_info self;
  if (!dladdr((void *)&ocannl_has_shared_openmp, &self)) return -1;
  for (int i = 0; i < (int)(sizeof addrs / sizeof *addrs); ++i) {
    if (!addrs[i]) continue;
    Dl_info sym;
    if (!dladdr(addrs[i], &sym)) return -1;
    if (sym.dli_fbase != self.dli_fbase && sym.dli_fname && sym.dli_fname[0] != '\0')
      return 1;
  }
  return 0;
}
#endif
|}

let maybe_run_openmp_linkage_probe () =
  let rec find = function
    | tag :: dir :: _ when String.equal tag openmp_linkage_probe_tag -> Some dir
    | _ :: rest -> find rest
    | [] -> None
  in
  match find (Array.to_list Stdlib.Sys.argv |> List.tl |> Option.value ~default:[]) with
  | None -> ()
  | Some dir -> (
      if Stdlib.Sys.win32 then (
        Unix.putenv "TEMP" dir;
        Unix.putenv "TMP" dir)
      else Unix.putenv "TMPDIR" dir;
      let src = Stdlib.Filename.concat dir "openmp_linkage.c" in
      let lib =
        Stdlib.Filename.concat dir ("libopenmp_linkage" ^ Utils.dynamic_library_extension)
      in
      let log = Stdlib.Filename.concat dir "openmp_linkage.log" in
      Stdio.Out_channel.write_all src ~data:openmp_linkage_fixture_source;
      let cmd =
        Printf.sprintf "%s %s %s -o %s %s > %s 2>&1" (Cc_backend.compiler_command ())
          (Stdlib.Filename.quote src)
          (Cc_backend.kernel_compiler_flags ())
          (Stdlib.Filename.quote lib)
          (Lazy.force Cc_backend.kernel_link_flags)
          (Stdlib.Filename.quote log)
      in
      let rc = Stdlib.Sys.command cmd in
      if rc <> 0 || not (Stdlib.Sys.file_exists lib) then (
        let compiler_log =
          if Stdlib.Sys.file_exists log then Stdio.In_channel.read_all log else "(no log)"
        in
        Stdio.eprintf "openmp linkage probe build failed (exit %d): %s\n%s\n%!" rc cmd compiler_log;
        Stdlib.exit 1);
      match Dl.dlopen ~filename:lib ~flags:[ Dl.RTLD_NOW ] with
      | exception Dl.DL_error msg ->
          Stdio.eprintf "openmp linkage probe dlopen failed: %s\n%!" msg;
          Stdlib.exit 1
      | handle -> (
          match
            Foreign.foreign ~from:handle "ocannl_has_shared_openmp"
              Ctypes.(void @-> returning int)
              ()
          with
          | exception Dl.DL_error msg ->
              Stdio.eprintf "openmp linkage probe symbol lookup failed: %s\n%!" msg;
              Stdlib.exit 1
          | 1 ->
              Stdio.printf "SHARED_OPENMP=1\n%!";
              Stdlib.exit 0
          | 0 ->
              Stdio.printf "SHARED_OPENMP=0\n%!";
              Stdlib.exit 0
          | n ->
              Stdio.eprintf "openmp linkage probe failed with code %d\n%!" n;
              Stdlib.exit 1))

let () = maybe_run_openmp_linkage_probe ()
let () = Sweep.maybe_run_child fresh_cases
let remove_tree = Test_utils.remove_tree

let with_fresh_dir ~parent f =
  let dir = Stdlib.Filename.temp_file ~temp_dir:parent "child-" "" in
  Stdlib.Sys.remove dir;
  Unix.mkdir dir 0o700;
  Exn.protect ~f:(fun () -> f dir) ~finally:(fun () -> remove_tree dir)

let run_fresh_cc_sweeps parent =
  let fresh_tmp f = with_fresh_dir ~parent (fun dir -> f (Some (Sweep.temp_dir_env dir))) in
  let missing_tmp f =
    with_fresh_dir ~parent (fun dir ->
        let missing = Stdlib.Filename.concat (Stdlib.Filename.concat dir "missing") "sub" in
        f (Some (Sweep.temp_dir_env missing)))
  in
  let stale_probe_tmp f =
    with_fresh_dir ~parent (fun dir ->
        let probe_dir = probe_cache_dir_for_temp_dir dir in
        Unix.mkdir probe_dir 0o700;
        let stale_path = Stdlib.Filename.concat probe_dir stale_staging_name in
        Stdio.Out_channel.write_all stale_path ~data:"stale";
        Unix.utimes stale_path 1. 1.;
        f (Some (Sweep.temp_dir_env dir)))
  in
  let readonly_probe_tmp f =
    with_fresh_dir ~parent (fun dir ->
        let probe_dir = probe_cache_dir_for_temp_dir dir in
        Unix.mkdir probe_dir 0o500;
        f (Some (Sweep.temp_dir_env dir)))
  in
  let readonly_dir_refuses =
    if Stdlib.Sys.win32 then false
    else
      with_fresh_dir ~parent (fun dir ->
          let probe_dir = probe_cache_dir_for_temp_dir dir in
          Unix.mkdir probe_dir 0o500;
          let probe_file = Stdlib.Filename.concat probe_dir "write_probe" in
          match Unix.openfile probe_file [ Unix.O_CREAT; Unix.O_WRONLY ] 0o600 with
          | fd ->
              Unix.close fd;
              false
          | exception Unix.Unix_error ((Unix.EACCES | Unix.EPERM), _, _) -> true)
  in
  let readonly_dir_leg =
    Verdict.leg ~aggregation:`Environment ~when_:readonly_dir_refuses
      ~on:"environment without enforced read-only directory permissions" ()
  in
  let compiler_probe_args =
    [ "--ocannl_cc_backend_probe_cache=true"; "--ocannl_cc_backend_compiler_command=" ]
  in
  let claim_fresh ~site ~check_clean ~with_child_env ~extra_args ~case =
    let r = Sweep.run_fresh ~with_child_env ~extra_args ~case () in
    Sweep.report_fresh site r;
    p (site ^ ": uninterrupted, the call takes its expected branch") r.Sweep.branch_ok;
    p (site ^ ": a Break at each of its sampled allocations escapes") (Sweep.fresh_escapes r);
    if check_clean then
      p (site ^ ": every interrupted child left no temporary file behind") (r.Sweep.unclean = 0)
  in
  claim_fresh ~site:"cc probe_cache_dir (missing parent)" ~check_clean:false
    ~with_child_env:missing_tmp ~extra_args:compiler_probe_args ~case:"probe-cache-dir";
  claim_fresh ~site:"cc cached_probe (cleanup_stale_once)" ~check_clean:false
    ~with_child_env:stale_probe_tmp ~extra_args:compiler_probe_args
    ~case:"cached-probe-cleanup-stale";
  List.iter publish_frames ~f:(fun name ->
      claim_fresh
        ~site:(Printf.sprintf "cc cached_probe (miss and publish, %s)" name)
        ~check_clean:false ~with_child_env:fresh_tmp ~extra_args:compiler_probe_args
        ~case:(publish_case ~case:"cached-probe-miss-publish" name));
  with_fresh_dir ~parent (fun warmed_dir ->
      let warm_env = Some (Sweep.temp_dir_env warmed_dir) in
      let warmed =
        Sweep.warm_fresh
          ~with_child_env:(fun f -> f warm_env)
          ~extra_args:compiler_probe_args ~case:"cached-probe-warm" ()
      in
      let probe_dir = probe_cache_dir_for_temp_dir warmed_dir in
      let sentinel_installed =
        if not (warmed && Stdlib.Sys.file_exists probe_dir && Stdlib.Sys.is_directory probe_dir)
        then false
        else
          let entries =
            Stdlib.Sys.readdir probe_dir |> Array.to_list
            |> List.filter ~f:(fun name -> not (Utils.Atomic_file.is_staging_file name))
          in
          match entries with
          | [ entry ] -> (
              let path = Stdlib.Filename.concat probe_dir entry in
              match String.lsplit2 (Stdio.In_channel.read_all path) ~on:'\n' with
              | Some (marker, _) when not (String.is_empty marker) ->
                  Stdio.Out_channel.write_all path ~data:(marker ^ "\n" ^ cached_hit_sentinel);
                  true
              | _ -> false)
          | _ -> false
      in
      p "cc cached_probe (hit): warm child published an entry replaced with a sentinel"
        sentinel_installed;
      claim_fresh ~site:"cc cached_probe (hit)" ~check_clean:false
        ~with_child_env:(fun f -> f warm_env)
        ~extra_args:compiler_probe_args ~case:"cached-probe-hit");
  List.iter publish_refused_frames ~f:(fun name ->
      let site = Printf.sprintf "cc cached_probe (publish refused, %s)" name in
      let result =
        lazy
          (let r =
             Sweep.run_fresh ~with_child_env:readonly_probe_tmp ~extra_args:compiler_probe_args
               ~case:(publish_case ~case:"cached-probe-publish-refused" name)
               ()
           in
           Sweep.report_fresh site r;
           r)
      in
      in_legf ~leg:readonly_dir_leg "%s: uninterrupted, the call takes its expected branch" site
        (fun label -> p label (Lazy.force result).Sweep.branch_ok);
      in_legf ~leg:readonly_dir_leg "%s: a Break at each of its sampled allocations escapes" site
        (fun label -> p label (Sweep.fresh_escapes (Lazy.force result))));
  claim_fresh ~site:"cc probe_compiles (arch_flags)" ~check_clean:true ~with_child_env:fresh_tmp
    ~extra_args:
      [
        "--ocannl_cc_backend_probe_cache=false";
        "--ocannl_cc_backend_arch_flags=auto";
        "--ocannl_cc_backend_simd_flags=none";
        "--ocannl_cc_parallel_grid=none";
        "--ocannl_cc_backend_fp_contract=off";
      ]
    ~case:"probe-compiles";
  let fp_args =
    [
      "--ocannl_cc_backend_probe_cache=false";
      "--ocannl_cc_backend_arch_flags=none";
      "--ocannl_cc_backend_simd_flags=none";
      "--ocannl_cc_fp16_arithmetic=none";
      "--ocannl_cc_parallel_grid=none";
      "--ocannl_cc_backend_fp_contract=off";
    ]
  in
  claim_fresh ~site:"cc target_fingerprint (dump)" ~check_clean:true ~with_child_env:fresh_tmp
    ~extra_args:fp_args ~case:"target-fingerprint-dump";
  claim_fresh ~site:"cc target_fingerprint (read)" ~check_clean:true ~with_child_env:fresh_tmp
    ~extra_args:fp_args ~case:"target-fingerprint-read";
  let timing_identity_args =
    [
      "--ocannl_cc_backend_probe_cache=false";
      "--ocannl_cc_backend_arch_flags=none";
      "--ocannl_cc_backend_simd_flags=none";
      "--ocannl_cc_parallel_grid=none";
      "--ocannl_cc_backend_fp_contract=off";
    ]
  in
  claim_fresh ~site:"cc timing_identity (cpu_model)" ~check_clean:true ~with_child_env:fresh_tmp
    ~extra_args:timing_identity_args ~case:"timing-identity-cpu-model";
  claim_fresh ~site:"cc timing_identity (its own frame)" ~check_clean:true ~with_child_env:fresh_tmp
    ~extra_args:timing_identity_args ~case:"timing-identity";
  let openmp_args =
    [
      "--ocannl_cc_backend_probe_cache=false";
      "--ocannl_cc_backend_arch_flags=none";
      "--ocannl_cc_backend_simd_flags=none";
      "--ocannl_cc_parallel_grid=openmp";
      "--ocannl_cc_backend_fp_contract=off";
    ]
  in
  let openmp_supported =
    Option.equal String.equal
      (List.Assoc.find
         (Context.Cc_backend.host_capabilities ())
         ~equal:String.equal "parallel_grid")
      (Some "openmp")
  in
  let openmp_leg =
    Verdict.leg ~aggregation:`Environment ~when_:openmp_supported
      ~on:"toolchain without the OpenMP grid (e.g. Apple clang dispatch)" ()
  in
  (* Independent shared-linkage check (mirroring [schedule_cache_device.ml:379-416]): spawns a fresh
     child under [openmp_args] so it builds a shared library with the child's exact kernel compiler
     and link flags, loads it via [Dl.dlopen], and asks whether any of the imported OpenMP entry
     points resolves outside the library itself. Fails loudly on build, load, or child errors; only
     an explicit [SHARED_OPENMP=0] observation closes [shared_openmp_leg] (static OpenMP linkage,
     which still runs the outer-handler sweep above). *)
  let shared_openmp_linked () =
    with_fresh_dir ~parent (fun dir ->
        let ((status, stdout, _) as res) =
          Fresh_process.run (openmp_args @ [ openmp_linkage_probe_tag; dir ])
        in
        match status with
        | Unix.WEXITED 0 -> (
            match
              List.filter (String.split_lines stdout) ~f:(String.is_prefix ~prefix:"SHARED_OPENMP=")
            with
            | [ "SHARED_OPENMP=1" ] -> true
            | [ "SHARED_OPENMP=0" ] -> false
            | _ ->
                Fresh_process.report ~label:"shared-openmp-linkage" res;
                failwith
                  "shared-openmp-linkage probe did not report an explicit SHARED_OPENMP verdict")
        | _ ->
            Fresh_process.report ~label:"shared-openmp-linkage" res;
            failwith "shared-openmp-linkage probe failed")
  in
  let shared_openmp_leg =
    Verdict.sub_leg openmp_leg
      ~when_:(lazy (shared_openmp_linked ()))
      ~on:"toolchain without a shared OpenMP provider image"
  in
  let openmp_with_child exec =
    with_fresh_dir ~parent (fun dir ->
        let res = exec (Some (Sweep.temp_dir_env dir)) in
        (* Checked from the parent after the child exits: on POSIX every temporary must be gone; on
           Windows an OpenMP probe DLL is deliberately never unloaded while the child runs, so only
           non-DLL temporaries (.c, .log, .o) must be gone. *)
        let remaining = snapshot dir in
        let ok =
          if Stdlib.Sys.win32 then
            List.for_all remaining ~f:(fun name ->
                String.is_suffix name ~suffix:Utils.dynamic_library_extension)
          else List.is_empty remaining
        in
        (res, ok))
  in
  let openmp_outer_result =
    lazy
      (let r =
         Sweep.run_fresh ~with_child:openmp_with_child ~extra_args:openmp_args
           ~case:"probe-openmp-provider-outer" ()
       in
       Sweep.report_fresh "cc probe_openmp_provider (outer)" r;
       r)
  in
  in_leg ~leg:openmp_leg
    "cc probe_openmp_provider (outer): uninterrupted, the call takes its expected branch"
    (fun label -> p label (Lazy.force openmp_outer_result).Sweep.branch_ok);
  in_leg ~leg:openmp_leg
    "cc probe_openmp_provider (outer): a Break at each of its sampled allocations escapes"
    (fun label -> p label (Sweep.fresh_escapes (Lazy.force openmp_outer_result)));
  in_leg ~leg:openmp_leg
    "cc probe_openmp_provider (outer): every interrupted child left no temporary file behind \
     (Windows mapped OpenMP DLL aside)" (fun label ->
      p label ((Lazy.force openmp_outer_result).Sweep.unclean = 0));
  let openmp_digest_result =
    lazy
      (let r =
         Sweep.run_fresh ~with_child:openmp_with_child ~extra_args:openmp_args
           ~case:"probe-openmp-provider-digest" ()
       in
       Sweep.report_fresh "cc probe_openmp_provider (provider digest)" r;
       r)
  in
  in_leg ~leg:shared_openmp_leg
    "cc probe_openmp_provider (provider digest): uninterrupted, the call takes its expected branch"
    (fun label -> p label (Lazy.force openmp_digest_result).Sweep.branch_ok);
  in_leg ~leg:shared_openmp_leg
    "cc probe_openmp_provider (provider digest): a Break at each of its sampled allocations escapes"
    (fun label -> p label (Sweep.fresh_escapes (Lazy.force openmp_digest_result)));
  in_leg ~leg:shared_openmp_leg
    "cc probe_openmp_provider (provider digest): every interrupted child left no temporary file \
     behind (Windows mapped OpenMP DLL aside)" (fun label ->
      p label ((Lazy.force openmp_digest_result).Sweep.unclean = 0));
  let bad_flag_args =
    [
      "--ocannl_cc_backend_probe_cache=false";
      "--ocannl_cc_backend_compiler_command=ocannl_nonexistent_compiler_gh2850";
      "--ocannl_cc_backend_arch_flags=none";
      "--ocannl_cc_backend_simd_flags=none";
      "--ocannl_cc_fp16_arithmetic=none";
      "--ocannl_cc_parallel_grid=none";
      "--ocannl_cc_backend_fp_contract=off";
      "--ocannl_cc_vector_bytes=0";
    ]
  in
  claim_fresh ~site:"cc failed-compile log read" ~check_clean:true ~with_child_env:fresh_tmp
    ~extra_args:bad_flag_args ~case:"failed-compile-log-read";
  claim_fresh ~site:"cc post-failure toolchain diagnosis" ~check_clean:true
    ~with_child_env:fresh_tmp ~extra_args:bad_flag_args ~case:"post-failure-diagnosis"

let load_witness_header =
  {|#if defined(__GNUC__)
#include <stdio.h>
#include <stdlib.h>
static void __attribute__((constructor)) ocannl_gh2850_on_load(void) {
  const char *p = getenv("CC_LOAD_WITNESS_PATH");
  if (p) {
    FILE *f = fopen(p, "a");
    if (f) {
      fputc('L', f);
      fclose(f);
    }
  }
}
static void __attribute__((destructor)) ocannl_gh2850_on_unload(void) {
  const char *p = getenv("CC_LOAD_WITNESS_PATH");
  if (p) {
    FILE *f = fopen(p, "a");
    if (f) {
      fputc('U', f);
      fclose(f);
    }
  }
}
#endif
|}

(* The functions a compile allocates in, by the name of their innermost frame. [c_compile_and_load]
   only calls the steps and allocates nothing itself. *)
let pipeline_frames =
  [
    "Cc_compile.compile_source";
    "Cc_compile.Compile_steps.";
    "Cc_compile.own_file";
    "Cc_compile.load_retrying_signing_refusal";
  ]

let run directory witness_dir =
  let ctx = Context.cpu () in
  let x = TDSL.range 16 in
  let%op a = 2. *. x in
  let%op b = a + 1. in
  let%op c = b *. b in
  let comp =
    Train.forward c
    |> Ir.Assignments.with_requests
         [ (a.Tensor.value, Ir.Tnode.Materialize); (b.Tensor.value, Ir.Tnode.Materialize) ]
  in
  let compiles = ref 0 in
  (* A fresh name per compile: the kernel's name is in its source, so no compile is a cache hit. *)
  let compile () =
    Int.incr compiles;
    let name = Printf.sprintf "irq_%d_%d" (Unix.getpid ()) !compiles in
    Cc_backend.with_split_settings { part_weight = 1; jobs = 3; unit_min_bytes = 0 } (fun () ->
        ignore (Context.compile ~name ctx comp Ir.Indexing.Empty : Context.t * Context.routine))
  in
  (* One compile first: whatever the first compile of a process creates for good is there before the
     snapshot. *)
  compile ();
  let before = snapshot directory in
  (* The one window no caller can close: [Unix.open_process_out] has started the process and is
     still registering it ([Unix.open_proc]'s registration, [Hashtbl.add]), so the process exists
     and its channel was never returned. A [Break] there leaves a compiler the compile cannot know
     of. *)
  let unhanded frames =
    List.exists frames ~f:(fun f ->
        String.equal f "Unix.open_proc.(fun)" || String.equal f "Stdlib__Hashtbl.add")
  in
  let excused = ref 0 in
  let clean ~fired_at =
    let children = no_children () in
    (* Whatever this run left is cleared before the next, so each run is judged on its own. *)
    (try
       while true do
         ignore (Unix.waitpid [] (-1) : int * Unix.process_status)
       done
     with Unix.Unix_error _ -> ());
    let added =
      List.filter (snapshot directory) ~f:(fun f -> not (List.mem before f ~equal:String.equal))
    in
    List.iter added ~f:(fun f -> Stdlib.Sys.remove (Stdlib.Filename.concat directory f));
    let clean = children && List.is_empty added in
    if (not clean) && unhanded fired_at then (
      Int.incr excused;
      true)
    else clean
  in
  let units_before = Cc_backend.translation_units_compiled () in
  let sweep within = lazy (Sweep.run ~within ~after:clean compile) in
  let starting = sweep (Sweep.in_function "Unix.open_process_out")
  and reaping = sweep (Sweep.in_function "Unix.close_process_out") in
  let in_compile_pipeline = function
    | frame :: _ ->
        List.exists pipeline_frames ~f:(fun name -> String.is_substring frame ~substring:name)
    | [] -> false
  in
  let split_fired = ref [] and single_fired = ref [] in
  let recording fired after ~fired_at =
    Option.iter (List.hd fired_at) ~f:(fun frame -> fired := frame :: !fired);
    after ~fired_at
  in
  (* A listed name that matches nothing -- its function renamed, or moved to another module -- only
     thins the sweep, whose other claims stay true over what is left. *)
  let claim_every_name_swept ~fired label =
    p_all label pipeline_frames ~f:(fun name ->
        let hits = List.count !fired ~f:(String.is_substring ~substring:name) in
        Stdio.eprintf "%s: %d at %s (not part of the golden)\n%!" label hits name;
        hits > 0)
  in
  let split_pipeline =
    lazy (Sweep.run ~within:in_compile_pipeline ~after:(recording split_fired clean) compile)
  in
  let witness_h = Stdlib.Filename.concat witness_dir "load_witness.h" in
  let witness_log = Stdlib.Filename.concat witness_dir "load_witness.log" in
  let base_compiler = Cc_backend.compiler_command () in
  let single_config =
    if Stdlib.Sys.win32 then [ ("cc_parallel_grid", "none") ]
    else (
      Stdio.Out_channel.write_all witness_h ~data:load_witness_header;
      Stdio.Out_channel.write_all witness_log ~data:"";
      Unix.putenv "CC_LOAD_WITNESS_PATH" witness_log;
      [
        ("cc_parallel_grid", "none");
        ( "cc_backend_compiler_command",
          base_compiler ^ " -include " ^ Stdlib.Filename.quote witness_h );
      ])
  in
  let total_loads = ref 0 and unmatched_loads = ref 0 in
  let single_compile () =
    Int.incr compiles;
    let name = Printf.sprintf "irq_single_%d_%d" (Unix.getpid ()) !compiles in
    Utils.with_stated_config single_config (fun () ->
        Cc_backend.with_split_settings { part_weight = 0; jobs = 1; unit_min_bytes = 0 } (fun () ->
            ignore (Context.compile ~name ctx comp Ir.Indexing.Empty : Context.t * Context.routine)))
  in
  let single_clean ~fired_at:_ =
    let added =
      List.filter (snapshot directory) ~f:(fun f -> not (List.mem before f ~equal:String.equal))
    in
    List.iter added ~f:(fun f ->
        try Stdlib.Sys.remove (Stdlib.Filename.concat directory f) with Stdlib.Sys_error _ -> ());
    if not Stdlib.Sys.win32 then (
      let events =
        if Stdlib.Sys.file_exists witness_log then Stdio.In_channel.read_all witness_log else ""
      in
      Stdio.Out_channel.write_all witness_log ~data:"";
      let loads = String.count events ~f:(Char.equal 'L') in
      let unloads = String.count events ~f:(Char.equal 'U') in
      total_loads := !total_loads + loads;
      if loads <> unloads then Int.incr unmatched_loads);
    List.is_empty added
  in
  let single_pipeline =
    Sweep.run ~within:in_compile_pipeline
      ~after:(recording single_fired single_clean)
      single_compile
  in
  Sweep.report "single-unit compile pipeline" single_pipeline;
  if not Stdlib.Sys.win32 then
    Stdio.eprintf
      "single-unit compile pipeline load witness: %d interrupted loads after dlopen, %d unclosed \
       (not part of the golden)\n\
       %!"
      !total_loads !unmatched_loads;
  p "single-unit compile pipeline: uninterrupted, the compile succeeds"
    (Result.is_ok single_pipeline.Sweep.uninterrupted);
  p "single-unit compile pipeline: a Break at each of its sampled allocations escapes the compile"
    (Sweep.escapes single_pipeline);
  p "single-unit compile pipeline: every interrupted compile left no file behind"
    (single_pipeline.Sweep.unclean = 0);
  claim_every_name_swept ~fired:single_fired
    "single-unit compile pipeline: every listed function was interrupted at least once";
  in_leg ~leg:posix_load_witness_leg
    "single-unit compile pipeline: every interrupted compile after dlopen closed its loaded handle"
    (fun label -> p label (!total_loads > 0 && !unmatched_loads = 0));
  List.iter
    [
      ("a compiler starting", starting);
      ("a compiler being reaped", reaping);
      ("split compile pipeline", split_pipeline);
    ]
    ~f:(fun (what, result) ->
      in_legf ~leg:split_leg "%s: uninterrupted, the compile succeeds" what (fun label ->
          p label (Result.is_ok (Lazy.force result).Sweep.uninterrupted));
      in_legf ~leg:split_leg "%s: a Break at each of its sampled allocations escapes the compile"
        what (fun label ->
          let r = Lazy.force result in
          Sweep.report what r;
          p label (Sweep.escapes r));
      in_legf ~leg:split_leg
        "%s: every interrupted compile reaped its compilers and left no file, the process the \
         standard library had not yet handed back aside"
        what (fun label -> p label ((Lazy.force result).Sweep.unclean = 0)));
  in_leg ~leg:split_leg
    "split compile pipeline: every listed function was interrupted at least once" (fun label ->
      ignore (Lazy.force split_pipeline : _ Sweep.t);
      claim_every_name_swept ~fired:split_fired label);
  in_leg ~leg:split_leg "the compiles were split into several translation units" (fun label ->
      p label (Cc_backend.translation_units_compiled () - units_before >= 2));
  if not Stdlib.Sys.win32 then
    Stdio.eprintf
      "%d interrupted compiles left a process the standard library had not handed back (not part \
       of the golden)\n\
       %!"
      !excused

let () =
  let original = Stdlib.Filename.get_temp_dir_name () in
  let dir = Stdlib.Filename.temp_file "ocannl-irq-" "" in
  Stdlib.Sys.remove dir;
  Unix.mkdir dir 0o700;
  let fresh_parent = Stdlib.Filename.temp_file "ocannl-irq-fresh-" "" in
  Stdlib.Sys.remove fresh_parent;
  Unix.mkdir fresh_parent 0o700;
  Stdlib.Filename.set_temp_dir_name dir;
  Exn.protect
    ~f:(fun () ->
      run dir fresh_parent;
      run_fresh_cc_sweeps fresh_parent)
    ~finally:(fun () ->
      Stdlib.Filename.set_temp_dir_name original;
      (* On Windows the uninterrupted warm-up DLL can stay mapped until process exit; best-effort
         teardown avoids failing after every claim has passed. *)
      (try remove_tree dir with Stdlib.Sys_error _ | Unix.Unix_error _ -> ());
      try remove_tree fresh_parent with Stdlib.Sys_error _ | Unix.Unix_error _ -> ())
