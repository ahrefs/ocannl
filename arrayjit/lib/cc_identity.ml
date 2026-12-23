open Base
module Lazy = Utils.Lazy
open Ir

(* The configured flags say what was ASKED for; this fingerprint says what the toolchain will
   actually do with it (Codex P1 on PR #337). The fingerprint uses the resolved architecture and
   SIMD flags, and [compiler_command ()] is usually the word [cc] -- so two machines sharing a cache
   directory can hold identical keys while targeting different microarchitectures, or the same one
   through different compiler versions, and one machine's winner poisons the other's measurements.
   The compiler's own predefined macros under the configured flags fingerprint both at once
   ([__clang_major__], [__AVX2__], [__ARM_FEATURE_FP16_VECTOR_ARITHMETIC], ...): one subprocess,
   cached per machine like every other probe. A toolchain that cannot dump them degrades to the flag
   spelling, which is what the tag had before. *)
let target_fingerprint =
  lazy
    (Cc_toolchain.cached_probe ~name:"target"
       ~compute:(fun () ->
         (* Resolved before the temporaries exist: the flags are probes of their own. *)
         let flags = String.strip (Cc_toolchain.arch_flags () ^ " " ^ Cc_toolchain.simd_flags ()) in
         let fingerprint =
           Cc_toolchain.with_temporaries (fun temp ->
               let src = temp (fun () -> Stdlib.Filename.temp_file "ocannl_cc_probe_" ".c") in
               let out = temp (fun () -> Stdlib.Filename.temp_file "ocannl_cc_probe_" ".txt") in
               let log = temp (fun () -> Stdlib.Filename.temp_file "ocannl_cc_probe_" ".log") in
               let dumped =
                 try
                   Stdio.Out_channel.write_all src ~data:"";
                   let cmd =
                     Printf.sprintf "%s %s -dM -E %s > %s 2> %s"
                       (Cc_toolchain.compiler_command ())
                       flags (Stdlib.Filename.quote src) (Stdlib.Filename.quote out)
                       (Stdlib.Filename.quote log)
                   in
                   Stdlib.Sys.command cmd = 0
                 with Stdlib.Sys_error _ | Unix.Unix_error _ -> false
               in
               if not dumped then None
               else
                 try
                   let data = Stdio.In_channel.read_all out in
                   (* An empty dump is a compiler that accepted the flags and printed nothing: no
                      fingerprint, not a fingerprint of nothing. *)
                   if String.is_empty (String.strip data) then None
                   else Some (String.prefix (Stdlib.Digest.to_hex (Stdlib.Digest.string data)) 16)
                 with Stdlib.Sys_error _ -> None)
         in
         Option.value fingerprint ~default:"no-target-fingerprint")
       ())

let cpu_model =
  lazy
    (try
       if Stdlib.Sys.file_exists "/proc/cpuinfo" then
         Stdio.In_channel.read_lines "/proc/cpuinfo"
         |> List.filter ~f:(fun line ->
             String.is_prefix line ~prefix:"model name" || String.is_prefix line ~prefix:"Hardware")
         |> List.dedup_and_sort ~compare:String.compare
         |> String.concat ~sep:";"
       else if String.equal Stdlib.Sys.os_type "Win32" then
         Option.value (Stdlib.Sys.getenv_opt "PROCESSOR_IDENTIFIER") ~default:""
       else
         let ch =
           Unix.open_process_args_in "/usr/sbin/sysctl"
             [| "sysctl"; "-n"; "machdep.cpu.brand_string" |]
         in
         let value = Stdio.In_channel.input_all ch |> String.strip in
         match Unix.close_process_in ch with Unix.WEXITED 0 -> value | _ -> ""
     with Unix.Unix_error _ | Stdlib.Sys_error _ -> "")

(* {2 Split compilation (gh-ocannl-1603)}

   A C compiler's cost grows faster than linearly in a function's size: the serial baseline a cc
   search compiles first is one function of every statement of the routine, and on a
   [gpt2_mini_train] step clang -O3 took 127 s over it, against 30 s for the same statements as 62
   [noinline] functions in one translation unit, and 8 s for those spread over 8 units compiled
   concurrently. So a large kernel is rendered OUTLINED
   ([C_syntax.C_syntax_config.outline_part_weight], [cc_kernel_part_weight]), and a large batch is
   compiled as up to [cc_compile_jobs] translation units of at least [cc_compile_unit_min_bytes]
   each, by as many compiler processes, linked into one library. Neither changes what a kernel
   computes. Windows compiles one unit: the concurrent compile is verified on the Unix toolchains
   only. *)
type split_settings = { part_weight : int; jobs : int; unit_min_bytes : int }

(* gh-ocannl-1867: whether a [_uniform_lane] call's lane operand is bound-checked at run time
   ([Builtins_cc]'s [OCANNL_CHECKED_LANE], which aborts). It changes the kernel text, so the cache
   key hashes it ([codegen_tag]). *)
let check_lane_bounds_setting () =
  Utils.get_global_flag ~default:false ~arg_name:"debug_check_lane_bounds"

let split_override : split_settings option ref = ref None

(* Read apart from the other two: it is the one a cache key hashes ([codegen_tag]), and computing a
   key reads no key outside the [Keyed] class. *)
let part_weight_setting () =
  match !split_override with
  | Some split -> split.part_weight
  | None ->
      Utils.check_non_negative_int ~key:"cc_kernel_part_weight"
        (Utils.registered_int ~arg_name:"cc_kernel_part_weight")

let split_settings () =
  match !split_override with
  | Some split -> split
  | None ->
      let jobs =
        Utils.registered_keyword ~arg_name:"cc_compile_jobs"
          ~expected:"auto or a non-negative integer" ~parse:Utils.parse_compile_count
      in
      let unit_min_bytes =
        Utils.check_non_negative_int ~key:"cc_compile_unit_min_bytes"
          (Utils.registered_int ~arg_name:"cc_compile_unit_min_bytes")
      in
      let jobs = if String.equal Sys.os_type "Unix" then Int.max 1 jobs else 1 in
      { part_weight = part_weight_setting (); jobs; unit_min_bytes }

let with_split_settings split f =
  let saved = !split_override in
  split_override := Some split;
  Exn.protect ~f ~finally:(fun () -> split_override := saved)

(* gh-ocannl-572: the codegen knobs of this backend, as one signature for the autotune disk-cache
   key. They are consulted when a kernel is rendered and compiled -- after the lowered code the
   canonical digest names -- so two processes differing only in them digest identically while
   emitting different kernels, which is precisely the shape gh-ocannl-568 measured at 5.9x when a
   tf32-tuned winner replayed under default numerics. [cc_vector_bytes=0] degrades a [Vectorized]
   winner to serial lanes, [cc_parallel_grid=none] a Grid-parallel one to a serial loop, and the
   compiler flags decide what the emitted C becomes; a schedule crowned under one such regime is a
   measurement from another machine's worth of evidence.

   Resolved values, not raw settings: "auto" means a different thing per machine, and the resolvers
   are already forced by any compile that reaches here (the pool tag alone forces the parallel-grid
   probe). The pool signature itself is a separate key component and is not repeated here. *)
let codegen_tag ?(probes = Cc_toolchain.no_probes) () =
  let compiler = Cc_toolchain.compiler_command ~probes () in
  let target_fp =
    Option.value_or_thunk probes.target_fp ~default:(fun () -> Lazy.force target_fingerprint)
  in
  let arch = Cc_toolchain.arch_flags ~probes () in
  let simd = Cc_toolchain.simd_flags ~probes () in
  let vector_file = Cc_toolchain.vector_file_setting ~probes () in
  let fp16_support = Cc_toolchain.fp16_arithmetic_support ~probes () in
  let parallel_grid = Cc_toolchain.parallel_grid_syntax_setting ~probes () in
  let omp_env = Option.value probes.omp_env ~default:Stdlib.Sys.getenv_opt in
  let parts =
    [
      compiler;
      target_fp;
      Int.to_string (Cc_toolchain.optimization_level ());
      Option.value (Cc_toolchain.fast_math_flag ()) ~default:"fast-math-off";
      Option.value (Cc_toolchain.fp_contract_flag ~probes ()) ~default:"fp-contract-default";
      arch;
      simd;
      Int.to_string vector_file.bytes;
      Int.to_string vector_file.registers;
      (match fp16_support with
      | `None -> "fp16-none"
      | `Promoted -> "fp16-promoted"
      | `Native -> "fp16-native");
      (* gh-ocannl-1603: where a large kernel's function boundaries fall. *)
      "part-weight=" ^ Int.to_string (part_weight_setting ());
    ]
    (* gh-ocannl-1867: only when on, so the default regime's keys are the ones it had. *)
    @ (if check_lane_bounds_setting () then [ "lane-bounds-check-v2" ] else [])
    (* The pool-parallel Grid rendering, and only when there IS one: with the grid syntax resolved
       to [`None], [C_syntax.collect_parallel_grid] returns before the chunk count or the
       privatization cap can reach the emitted code, so hashing them would retune identical serial
       kernels (Codex P2 on PR #337). *)
    @
    match parallel_grid with
    | `None -> [ "grid-none" ]
    | (`Dispatch | `Openmp) as mode ->
        let parallel_chunks = Cc_pool.parallel_grid_chunks_setting ~probes () in
        let runtime_controls =
          match mode with
          | `Dispatch -> []
          | `Openmp ->
              (* The OpenMP runtime's own controls decide the team every Grid loop executes on, and
                 they move nothing the pool tag is derived from -- that is process affinity (Codex
                 P1 on PR #337). OMP_NUM_THREADS=1 against 16 is the difference between a serial and
                 a parallel machine, which is the whole ranking; OMP_STACKSIZE bounds what a
                 privatized candidate may put on a worker's stack, so a winner crowned under a
                 raised stack must not replay under the default one; the wait policy decides whether
                 idle workers spin, which is most of a small kernel's repeat cost; and the runtimes'
                 own affinity variables place the team on cores the process mask does not name. Read
                 only here: libdispatch reads none of them.

                 A complete list is not on offer -- an OpenMP runtime has dozens of variables, and
                 vendor ones keep arriving -- so this covers the standard team, stack, wait and
                 affinity controls plus libgomp's and the Intel runtime's common equivalents
                 (including [GOMP_STACKSIZE], which libgomp honors when [OMP_STACKSIZE] is unset:
                 Codex P1 on PR #337). An unlisted variable degrades to what everything did before
                 this component existed: a shared key across two timing regimes. What is
                 deliberately absent is [OMP_SCHEDULE]: the emitted pragma is [schedule(static)],
                 which the variable cannot reach, so keying on it would only retune identical
                 loops. *)
              List.map
                [
                  "OMP_NUM_THREADS";
                  "OMP_DYNAMIC";
                  "OMP_THREAD_LIMIT";
                  "OMP_PROC_BIND";
                  "OMP_PLACES";
                  "OMP_MAX_ACTIVE_LEVELS";
                  "OMP_STACKSIZE";
                  "OMP_WAIT_POLICY";
                  "GOMP_STACKSIZE";
                  "GOMP_CPU_AFFINITY";
                  "GOMP_SPINCOUNT";
                  "KMP_AFFINITY";
                  "KMP_BLOCKTIME";
                ] ~f:(fun var -> var ^ "=" ^ Option.value (omp_env var) ~default:"")
        in
        (match mode with `Dispatch -> "grid-dispatch" | `Openmp -> "grid-openmp")
        :: runtime_controls
        @ [
            Int.to_string parallel_chunks;
            Int.to_string (Lazy.force C_syntax.per_chunk_private_bytes_cap);
            "grid-min-updates=" ^ Int.to_string (C_syntax.grid_min_updates ());
            "mma-macs-per-update=" ^ Int.to_string Cost_model.tile_mma_macs_per_update;
          ]
  in
  (* gh-ocannl-1457: a contraction-off compile renders a plain-add [Tile_mma] fallback, and its
     register tile, unfused, so a crown timed with the fused tile is not evidence for it. Only that
     regime adds a component, so every other key stays valid. *)
  let parts =
    if Cc_toolchain.contraction_off ~probes () then parts @ [ "mma-fallback-unfused" ] else parts
  in
  String.prefix (Stdlib.Digest.to_hex (Stdlib.Digest.string (String.concat ~sep:"\000" parts))) 8

(* gh-ocannl-1371: which kind of host a run had, from the probes and settings the renderer itself
   reads, so a log can say it without anything restating the probe logic. The ISA is what those
   probes found under the kernel flags -- the AVX2/FMA stage of [simd_flags], [avx512_target], and
   [native_vector_file]'s AArch64 answer, which is NEON's register file -- so it names the target
   the kernels are compiled for, which with the default [-march=native] is the host. *)
let host_capabilities () =
  let registers, native_bytes = Cc_toolchain.native_vector_file () in
  let isa =
    List.filter_opt
      [
        Option.some_if
          (String.is_substring (Cc_toolchain.simd_flags ()) ~substring:"avx2")
          "avx2+fma";
        Option.some_if (Cc_toolchain.avx512_target ()) "avx512f+bw+vl";
        Option.some_if (registers = 32 && native_bytes = 16) "neon";
      ]
  in
  (* [cpu_model] keeps /proc/cpuinfo's [model name\t: ...] lines whole, as the timing identity wants
     them; here only the values. *)
  let cpu =
    String.split (Lazy.force cpu_model) ~on:';'
    |> List.map ~f:(fun entry ->
        match String.lsplit2 entry ~on:':' with
        | Some (key, value)
          when String.is_prefix key ~prefix:"model name" || String.is_prefix key ~prefix:"Hardware"
          ->
            String.strip value
        | _ -> String.strip entry)
    |> String.concat ~sep:"; "
  in
  [
    ("cpu", cpu);
    ("cpus", Int.to_string (Utils.Cpu_topology.effective_cpu_count ()));
    ("pool", Cc_pool.pool_tag ());
    ("isa", if List.is_empty isa then "none-probed" else String.concat ~sep:"," isa);
    ("cc_vector_bytes", Int.to_string (Cc_toolchain.vector_bytes_setting ()));
    ("auto_vector_bytes", Int.to_string (Cc_toolchain.auto_vector_bytes ()));
    ("cc_vector_registers", Int.to_string (Cc_toolchain.vector_file_setting ()).registers);
    ("native_vector_file", Printf.sprintf "%dx%d" registers native_bytes);
    ( "fp16",
      match Cc_toolchain.fp16_arithmetic_support () with
      | `None -> "none"
      | `Promoted -> "promoted"
      | `Native -> "native" );
    (* gh-ocannl-1038: which runtime the pool-parallel Grid loops render against -- the probe that
       LINKS a dispatch or OpenMP program, so a libomp installed or removed under an unchanged
       compiler moves this answer, and with it every parallel kernel. *)
    ( "parallel_grid",
      match Cc_toolchain.parallel_grid_syntax_setting () with
      | `None -> "none"
      | `Dispatch -> "dispatch"
      | `Openmp -> "openmp" );
    ("compiler", Cc_toolchain.compiler_command ());
    ("arch_flags", Cc_toolchain.arch_flags ());
    ("simd_flags", Cc_toolchain.simd_flags ());
    (* gh-ocannl-1038: the digest [hardware_limits] carries of everything codegen consults after
       lowering -- the OpenMP runtime's own controls among them, which no OCANNL setting names. With
       it every field of this backend's [hardware_limits] is a function of this list. *)
    ("codegen_tag", codegen_tag ());
  ]

(* gh-ocannl-1026: the OpenMP runtime an [-fopenmp] kernel actually binds to. The compiler's search
   path only suggests one: the loader picks among libgomp/libomp copies by its own rules
   (LD_LIBRARY_PATH, rpath, an image already mapped), and lists of loaded objects can name two
   runtimes without saying which one supplied the entry points. So the probe is a library built and
   loaded exactly like a kernel -- same command, flags and link flags, after the pool restriction a
   kernel's [dlopen] also follows -- which asks the loader which image owns each OpenMP entry point
   it imports: those a parallel region calls (GCC's [GOMP_parallel], LLVM's [__kmpc_fork_call], the
   thread queries) as well as [omp_get_max_threads], since one image can interpose some of them and
   not others. The region entry points are weak: a runtime that lacks one leaves it unresolved. An
   entry point linked statically into the probe itself names no shared provider. *)
let openmp_provider_source =
  {|#if defined(_WIN32)
#include <windows.h>
#else
#define _GNU_SOURCE
#include <dlfcn.h>
#endif
/* Declared here rather than through <omp.h>: on Windows the address of a function imported
   without [dllimport] is a thunk inside the probe itself, and [dllimport] reads the import table. */
#if defined(_WIN32)
__declspec(dllimport) int omp_get_max_threads(void);
static const char *const ocannl_openmp_names[] = {"omp_get_max_threads"};
static void *ocannl_openmp_address(int i) { return i == 0 ? (void *)&omp_get_max_threads : 0; }
#else
int omp_get_max_threads(void);
int omp_get_num_threads(void);
int omp_get_thread_num(void);
extern void GOMP_parallel(void) __attribute__((weak));
extern void __kmpc_fork_call(void) __attribute__((weak));
static const char *const ocannl_openmp_names[] = {"omp_get_max_threads", "omp_get_num_threads",
  "omp_get_thread_num", "GOMP_parallel", "__kmpc_fork_call"};
static void *ocannl_openmp_address(int i) {
  switch (i) {
  case 0: return (void *)&omp_get_max_threads;
  case 1: return (void *)&omp_get_num_threads;
  case 2: return (void *)&omp_get_thread_num;
  case 3: return (void *)&GOMP_parallel;
  case 4: return (void *)&__kmpc_fork_call;
  default: return 0;
  }
}
#endif

const char *ocannl_openmp_entry(int i) {
  return i >= 0 && i < (int)(sizeof ocannl_openmp_names / sizeof *ocannl_openmp_names)
             ? ocannl_openmp_names[i] : 0;
}

/* The image the [i]th entry point resolved to; null when unresolved or resolved into the probe. */
const char *ocannl_openmp_provider(int i) {
  void *address = ocannl_openmp_entry(i) ? ocannl_openmp_address(i) : 0;
  if (!address) return 0;
#if defined(_WIN32)
  static char path[32768];
  const DWORD flags =
      GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
  HMODULE provider = NULL, self = NULL;
  if (!GetModuleHandleExA(flags, (LPCSTR)address, &provider)
      || !GetModuleHandleExA(flags, (LPCSTR)(void *)&ocannl_openmp_provider, &self)
      || provider == self)
    return 0;
  DWORD length = GetModuleFileNameA(provider, path, sizeof path);
  return length == 0 || length >= sizeof path ? 0 : path;
#else
  Dl_info provider, self;
  if (!dladdr(address, &provider) || !provider.dli_fname
      || !dladdr((void *)&ocannl_openmp_provider, &self)
      || provider.dli_fbase == self.dli_fbase)
    return 0;
  return provider.dli_fname;
#endif
}
|}

(* Each resolved entry point with its provider's path and content digest. [None] when the probe
   cannot answer or resolves nothing shared: the identity is then partial, as for any other
   unobserved input. A provider replaced on disk after this process loaded it is read as the new
   file. The probe library is never unloaded, as no OpenMP kernel is. *)
let probe_openmp_provider ~command_flags =
  ignore (Lazy.force Cc_pool.pool_restriction : Utils.Cpu_topology.pool_decision);
  let providers =
    Cc_toolchain.with_temporaries (fun temp ->
        try
          let src = temp (fun () -> Stdlib.Filename.temp_file "ocannl_cc_openmp_" ".c") in
          let log = temp (fun () -> Stdlib.Filename.temp_file "ocannl_cc_openmp_" ".log") in
          let lib =
            temp (fun () ->
                Utils.temp_library_file ~run_id:(Utils.get_global_run_id ())
                  "ocannl_openmp_provider")
          in
          Stdlib.Sys.remove lib;
          Stdio.Out_channel.write_all src ~data:openmp_provider_source;
          let command =
            Printf.sprintf "%s %s %s -o %s %s > %s 2>&1"
              (Cc_toolchain.compiler_command ())
              (Stdlib.Filename.quote src) command_flags (Stdlib.Filename.quote lib)
              (Lazy.force Cc_toolchain.kernel_link_flags)
              (Stdlib.Filename.quote log)
          in
          if Stdlib.Sys.command command <> 0 || not (Stdlib.Sys.file_exists lib) then []
          else
            let handle = Dl.dlopen ~filename:lib ~flags:[ RTLD_NOW ] in
            let entry =
              Foreign.foreign ~from:handle "ocannl_openmp_entry"
                Ctypes.(int @-> returning string_opt)
            in
            let provider =
              Foreign.foreign ~from:handle "ocannl_openmp_provider"
                Ctypes.(int @-> returning string_opt)
            in
            let rec entries i =
              match entry i with
              | None -> []
              | Some symbol ->
                  Option.to_list (Option.map (provider i) ~f:(fun path -> (symbol, path)))
                  @ entries (i + 1)
            in
            (* Each provider on its own: one that cannot be read (unlinked after loading) drops
               alone. *)
            List.filter_map (entries 0) ~f:(fun (symbol, path) ->
                match Stdlib.Digest.file path with
                | digest -> Some (symbol, path, Stdlib.Digest.to_hex digest)
                | exception Stdlib.Sys_error _ -> None)
        with Stdlib.Sys_error _ | Unix.Unix_error _ | Dl.DL_error _ -> [])
  in
  Option.some_if (not (List.is_empty providers)) providers

(* Probed once per compiler command and flags, under a lock: a kernel built under other settings is
   probed as it is built. *)
let openmp_runtime =
  let observed = Hashtbl.create (module String) in
  let lock = Stdlib.Mutex.create () in
  fun () ->
    match Cc_toolchain.parallel_grid_syntax_setting () with
    | `Dispatch | `None -> None
    | `Openmp ->
        let command_flags = Cc_toolchain.kernel_compiler_flags () in
        Stdlib.Mutex.protect lock (fun () ->
            Hashtbl.find_or_add observed
              (Cc_toolchain.compiler_command () ^ "\000" ^ command_flags)
              ~default:(fun () -> probe_openmp_provider ~command_flags))

let timing_identity () =
  try
    let model = Lazy.force cpu_model in
    if String.is_empty model then None
    else
      let host, os_build =
        match Utils.macos_timing_environment () with
        | Some environment -> environment
        | None -> (Unix.gethostname (), None)
      in
      let target = Lazy.force target_fingerprint in
      let target = if String.equal target "no-target-fingerprint" then None else Some target in
      let executable =
        Cc_toolchain.compiler_executable_identity (Cc_toolchain.compiler_command ())
      in
      let executable =
        if String.is_prefix executable ~prefix:"unresolved:" then None else Some executable
      in
      let openmp = openmp_runtime () in
      Some
        {
          Ir.Backend_intf.device_signature =
            Sexp.to_string ([%sexp_of: string * string] (host, model));
          toolchain_signature =
            (if
               Option.is_none target && Option.is_none executable && Option.is_none os_build
               && Option.is_none openmp
             then None
             else
               (* The OpenMP field is appended only when observed, so a dispatch or serial grid's
                  signature, and the entries stored under it, stay as they were. *)
               Some
                 (Sexp.List
                    ([
                       [%sexp_of: string option] target;
                       [%sexp_of: string option] executable;
                       [%sexp_of: string option] os_build;
                     ]
                    @ Option.to_list
                        (Option.map openmp ~f:(fun providers ->
                             Sexp.List
                               [
                                 Sexp.Atom "openmp_runtime";
                                 [%sexp_of: (string * string * string) list] providers;
                               ])))));
        }
  with Unix.Unix_error _ | Stdlib.Sys_error _ -> None
