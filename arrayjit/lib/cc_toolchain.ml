open Base
module Lazy = Utils.Lazy
open Ir

let name = "cc"
let optimization_level () = Utils.registered_int ~arg_name:"cc_backend_optimization_level"
let fast_math_enabled () = Utils.get_global_flag ~default:false ~arg_name:"cc_backend_fast_math"

(* The flag as passed to the compiler, shared by the compile line and the codegen tag so that the
   schedule cache's identity follows the flag's EXPANSION, not the boolean: [-ffast-math] minus
   [-ffinite-math-only]. The licence is reassociation, contraction, reciprocal approximation and no
   trapping -- never "assume no infinities". The lowering itself emits [-inf] (the [Max] neutral
   element, the default attention mask fill), and the online-softmax recurrence (gh-ocannl-483)
   rests on IEEE infinity arithmetic; under finite-math-only clang folds and reorders those into NaN
   (a masked-prefix row went NaN in the review of staging PR #737, reproduced on a five-line
   probe). *)
let fast_math_flag () =
  if fast_math_enabled () then Some "-ffast-math -fno-finite-math-only" else None

(* Toolchain probing -- resolving the compiler command, [arch_flags], [simd_flags],
   [parallel_grid_syntax_setting], [fp16_arithmetic_support] -- costs the better part of a dozen
   subprocesses per process: one [ocamlc -config], plus compile and link probes for each of the
   rest. Each is memoized by a [lazy], so the memoization is process-local, while a [dune build]
   runs a couple hundred test executables. On Windows, where process creation is an order of
   magnitude costlier than on Unix, that probing dominates short tests -- measured on one Windows
   box, test/operations/hello_world_dim1x1 runs in 1.52s probing against 1.00s cached.

   So memoize across processes too, in files under [probe_cache_dir]. The key covers everything that
   can change an answer without changing a file's identity: the settings feeding the probes, plus a
   digest of PATH standing in for which toolchain is active (an opam switch change, a different
   compiler in front). A stale entry would silently select wrong ISA flags, so the key errs towards
   re-probing; [cc_backend_probe_cache=false] bypasses the files entirely.

   Every failure degrades to probing in-process rather than raising: an unwritable temp directory, a
   torn or truncated file, a rename losing a race. Dune runs these executables in parallel, so
   several processes can probe at once and race to publish -- harmless, since they compute the same
   answer, and one file per probe keeps a publication from ever being interleaved with another's. *)
let probe_cache_marker = "ocannl-cc-probe-v1\n"

(* The cached values are interpolated straight into [Sys.command], so where they are stored is a
   privilege boundary, not a detail: a predictable name under a world-writable POSIX /tmp would let
   any local account pre-create a file bearing our marker and thereby choose the compiler command
   OCANNL runs. Hence a per-user directory created 0700, refused unless it really is a directory we
   own with no group/other access -- a squatted path (or a symlink, which is why this is [lstat] and
   not [stat]) fails the test and probing simply stays in-process, as it was before this cache.
   Ownership and permissions are checked on POSIX only: Windows has no equivalent exposure, its temp
   directory being per-user already, and it reports both halves synthetically -- [getuid] answers 1
   where [lstat] answers uid 0, and the mode always reads 0o777 -- so the test would reject OCANNL's
   own directory and quietly disable the cache on the platform that needs it most. That the path is
   a directory rather than a planted symlink is still checked everywhere. *)
let probe_cache_dir =
  lazy
    (let dir =
       Stdlib.Filename.concat
         (Stdlib.Filename.get_temp_dir_name ())
         (Printf.sprintf "ocannl_cc_probes_%d" (Unix.getuid ()))
     in
     try
       (try Unix.mkdir dir 0o700 with Unix.Unix_error (Unix.EEXIST, _, _) -> ());
       let st = Unix.lstat dir in
       let ours =
         match st.Unix.st_kind with
         | Unix.S_DIR ->
             Sys.win32 || (st.Unix.st_uid = Unix.getuid () && st.Unix.st_perm land 0o077 = 0)
         | _ -> false
       in
       Option.some_if ours dir
     with Unix.Unix_error _ -> None)

(* Whitespace-separated tokens, honoring quotes: the command is spelled for a shell, so a path
   containing spaces arrives quoted and splitting on the first space would fingerprint a
   fragment. *)
let shell_tokens command =
  let tokens = ref [] and current = Buffer.create 32 and quote = ref None in
  let flush () =
    if Buffer.length current > 0 then (
      tokens := Buffer.contents current :: !tokens;
      Buffer.clear current)
  in
  String.iter command ~f:(fun c ->
      match (!quote, c) with
      | Some q, _ when Char.equal q c -> quote := None
      | Some _, _ -> Buffer.add_char current c
      | None, ('"' | '\'') -> quote := Some c
      | None, (' ' | '\t') -> flush ()
      | None, _ -> Buffer.add_char current c);
  flush ();
  List.rev !tokens

let resolve_executable token =
  let candidates =
    if String.is_empty token then []
    else if String.exists token ~f:(fun c -> Char.equal c '/' || Char.equal c '\\') then [ token ]
    else
      let path = Option.value (Stdlib.Sys.getenv_opt "PATH") ~default:"" in
      let dirs = String.split path ~on:(if Sys.win32 then ';' else ':') in
      let exts = if Sys.win32 then [ ""; ".exe"; ".bat"; ".cmd" ] else [ "" ] in
      List.concat_map dirs ~f:(fun dir ->
          List.map exts ~f:(fun ext -> Stdlib.Filename.concat dir (token ^ ext)))
  in
  (* Executable, not merely present (Codex P1 on PR #337): a PATH search skips a non-executable file
     of the right name and runs a later one, so accepting the first regular file would key on a file
     the compile never runs -- and then an upgrade of the one it does run would go unnoticed. [X_OK]
     is meaningless on Windows, where OCaml's [access] does not implement it and the extension list
     above carries the same information. *)
  let is_executable path =
    Sys.win32
    ||
      try
        Unix.access path [ Unix.X_OK ];
        true
      with Unix.Unix_error _ -> false
  in
  List.find_map candidates ~f:(fun path ->
      match try Some (Unix.stat path) with Unix.Unix_error _ -> None with
      | Some ({ Unix.st_kind = Unix.S_REG; _ } as st) when is_executable path ->
          (* [stat], not [lstat]: /usr/bin/cc is a symlink, and it is the TARGET whose size and
             mtime move when the toolchain is upgraded. *)
          Some (Printf.sprintf "%s:%d:%.0f" path st.Unix.st_size st.Unix.st_mtime)
      | _ -> None)

(* The identity of the compiler EXECUTABLE, for the probe-cache key below (Codex P1 on PR #337). An
   in-place toolchain upgrade leaves the command name, the flags and PATH unchanged, so keyed on
   those alone every cached probe would keep answering for the old compiler indefinitely — the
   target fingerprint most absurdly of all, since noticing exactly this is its job. Resolved by
   walking PATH in process: asking anything would spend the subprocess the cache exists to save.
   Size and mtime, not a version string, for the same reason; an unresolvable command degrades to
   its spelling, which is what the key held before. *)

(* EVERY token that names an executable, not just the first (Codex P1 on PR #337): the command can
   be a wrapper — [ccache clang] — where the first token is the one that never changes, and flags
   simply do not resolve. The residual is a wrapper that names no compiler on its command line (a
   shell script calling one internally): its own file is fingerprinted, but not what it invokes,
   which nothing short of running it could see — [cc_backend_probe_cache=false] is the escape hatch
   there. *)
let compiler_executable_identity command =
  match List.filter_map (shell_tokens command) ~f:resolve_executable with
  | [] -> "unresolved:" ^ String.strip command
  | identities -> String.concat ~sep:"|" identities

(* Two stages, because the compiler command is itself one of the probes: with the setting unset it
   comes from [ocamlc -config], so a key that named the executable could not be built before that
   probe answered. The "compiler" probe is keyed on the settings alone, by this digest; every probe
   that RUNS the compiler is keyed on the executable it will run, by [executable_digest] below. *)
let settings_digest =
  lazy
    (* Raw settings, not resolved values: [arch_flags] is itself one of the probes cached here, so
       keying on its result would both invert the dependency and spend the probes the key exists to
       avoid. Nothing is lost -- what it resolves to is a function of the compiler and the target,
       and both are already pinned by the entries below.

       Every setting a cached probe CONSULTS has to be here (gh-ocannl-572, the same completeness
       rule as the schedule cache's): the fp16 probe compiles under [arch_flags () ^ simd_flags ()],
       so an explicit [cc_backend_simd_flags] can change its answer -- a target whose [_Float16]
       vector arithmetic only appears under the added flags -- and without the setting in the key
       the first run's answer would be served to the other configuration. *)
    (let key =
       String.concat ~sep:"\000"
         [
           Utils.get_global_arg ~default:"" ~arg_name:"cc_backend_compiler_command";
           Utils.get_global_arg ~default:"auto" ~arg_name:"cc_backend_arch_flags";
           Utils.get_global_arg ~default:"auto" ~arg_name:"cc_backend_simd_flags";
           Option.value (Stdlib.Sys.getenv_opt "PATH") ~default:"";
           (* The identity of [ocamlc] itself: with the command setting unset, the "compiler" probe
              caches what [ocamlc -config] reports, so an OCaml installation upgraded in place would
              keep naming the previous [c_compiler] -- or one that no longer exists (Codex P1 on PR
              #337). This is the base key's own executable, the one exemption the two-stage scheme
              leaves; downstream probes additionally key on the C compiler. *)
           compiler_executable_identity "ocamlc";
         ]
     in
     String.prefix (Stdlib.Digest.to_hex (Stdlib.Digest.string key)) 16)

let probe_cache_path ~digest ~name =
  Option.map (Lazy.force probe_cache_dir) ~f:(fun dir ->
      Stdlib.Filename.concat dir
        (Printf.sprintf "ocannl_cc_probe_%s_%s.txt" name (Lazy.force digest)))

(* [compute] must be deterministic given [digest]: its result is what every later process on this
   machine will use. [validate] rejects a cached value the caller cannot interpret, so that a
   foreign file carrying our marker re-probes instead of propagating a parse failure. *)
let cached_probe_under ~digest ?(validate = fun _ -> true) ~name ~compute () =
  match
    if Utils.get_global_flag ~default:true ~arg_name:"cc_backend_probe_cache" then
      probe_cache_path ~digest ~name
    else None
  with
  | None -> compute ()
  | Some path -> (
      (* Before the read, not after a miss: a hit is the common path, so sweeping only on the miss
         side would leave a staging file abandoned by a killed writer sitting in the probe directory
         for as long as the entry it was meant to replace stays valid (Codex P2, round 4). Once per
         directory per process either way. *)
      Utils.Atomic_file.cleanup_stale_once (Stdlib.Filename.dirname path);
      let cached =
        try
          let data = Stdio.In_channel.read_all path in
          (* The marker separates "the probe answered with the empty string" -- which [simd_flags]
             legitimately does -- from a half-written or foreign file. *)
          if String.is_prefix data ~prefix:probe_cache_marker then
            let value = String.drop_prefix data (String.length probe_cache_marker) in
            Option.some_if (validate value) value
          else None
        with Stdlib.Sys_error _ -> None
      in
      match cached with
      | Some value -> value
      | None ->
          let value = compute () in
          (* Publish by rename so a concurrent reader sees either the old file or the whole new one,
             never a partial write. [Atomic_file] stages inside the same (private) directory, which
             keeps the rename on one volume — it requires that — and keeps the staging file
             unreadable to anyone else too. The probe cache is an optimization, so every failure
             here is swallowed: the value has already been computed. *)
          (try Utils.Atomic_file.write_all ~path ~data:(probe_cache_marker ^ value) ()
           with Stdlib.Sys_error _ -> ());
          value)

type probed_pool_topology = {
  classes : Utils.Cpu_topology.core_class list;
  hypervisor : [ `Yes | `No | `Unknown ];
  effective : int;
  affinity_mask : int64 option;
}

(* Given answers to the host and toolchain probes (gh-ocannl-2522). A resolver reads its settings
   first and consults a field only where it would probe; at [None] it then runs the probe, so
   neither the record nor its default runs one. *)
type probes = {
  compiler : string option;
  target_fp : string option;
  arch : string option;
  simd : string option;
  fma_chain : string option;
  avx512 : bool option;
  native_vector_file : (int * int) option;
  fp16 : [ `None | `Promoted | `Native ] option;
  parallel_grid : [ `None | `Dispatch | `Openmp ] option;
  pool_topology : probed_pool_topology option;
  omp_env : (string -> string option) option;
}

let no_probes =
  {
    compiler = None;
    target_fp = None;
    arch = None;
    simd = None;
    fma_chain = None;
    avx512 = None;
    native_vector_file = None;
    fp16 = None;
    parallel_grid = None;
    pool_topology = None;
    omp_env = None;
  }

let compiler_command =
  let resolved =
    (* TODO: there's a direct way to get the compiler command from the OCaml compiler. *)
    lazy
      (cached_probe_under ~digest:settings_digest ~name:"compiler"
         ~compute:(fun () ->
           let ic = Unix.open_process_in "ocamlc -config" in
           let rec find_compiler () =
             match In_channel.input_line ic with
             | None -> "cc" (* Default fallback *)
             | Some line ->
                 if String.is_prefix line ~prefix:"c_compiler: " then
                   String.drop_prefix line 12 (* Length of "c_compiler: " *)
                 else find_compiler ()
           in
           let compiler = find_compiler () in
           ignore (Unix.close_process_in ic);
           compiler)
         ())
  in
  fun ?(probes = no_probes) () ->
    (* Resolve lazily rather than passing [Lazy.force resolved] as [~default]: that spawns [ocamlc
       -config] even when the setting makes the answer irrelevant. An empty setting means unset --
       which is how [ocannl_config.reference] spells it. *)
    match Utils.get_global_arg ~default:"" ~arg_name:"cc_backend_compiler_command" with
    | "" -> Option.value_or_thunk probes.compiler ~default:(fun () -> Lazy.force resolved)
    | command -> command

let executable_digest =
  lazy
    (let key =
       String.concat ~sep:"\000"
         [ Lazy.force settings_digest; compiler_executable_identity (compiler_command ()) ]
     in
     String.prefix (Stdlib.Digest.to_hex (Stdlib.Digest.string key)) 16)

(* Every probe that runs the compiler. *)
let cached_probe ?validate ~name ~compute () =
  cached_probe_under ~digest:executable_digest ?validate ~name ~compute ()

(* Cleanup that an interrupt cannot cut short (gh-ocannl-2793). A temporary's slot is emptied once
   its removal is done, so the removals still pending are exactly the non-empty slots. Nothing is
   allocated before the first removal, and an exception arriving during the cleanup -- an interrupt
   -- is held while the pending removals finish, then re-raised. The filesystem's refusal is
   dropped: the cleanup is best-effort. *)
let remove_slot slot =
  let path = !slot in
  if not (String.is_empty path) then (
    (try Stdlib.Sys.remove path with Stdlib.Sys_error _ -> ());
    slot := "")

let remove_slots slots = Utils.finish_cleanup (fun () -> List.iter slots ~f:remove_slot)

(* [f temp], where [temp make] allocates a temporary by [make] and owns it from the moment [make]
   returns: every owned temporary is removed whether [f] answers or raises. The probes contain only
   the filesystem's and the process layer's refusals, so an interrupt propagates through them
   (gh-ocannl-2793) and must not leave their files behind. *)
let with_temporaries f =
  (* The slot exists before the temporary does, and is filled by a store that cannot be interrupted:
     a temporary [make] has returned is never unowned. *)
  let owned = ref [] in
  let temp make =
    let slot = ref "" in
    owned := slot :: !owned;
    slot := make ();
    !slot
  in
  let cleanup () = List.iter !owned ~f:remove_slot in
  (* Not [Exn.protect]: its exception path allocates before it runs [~finally]. *)
  Utils.protect_cleanup ~finally:cleanup (fun () -> f temp)

(* Probe whether the configured compiler accepts [flags] on the translation unit [data]. [`Compile]
   is compile-only ([-c]); [`Link] builds a full executable ([data] must define [main]), catching
   runtimes that the compiler accepts flags for but cannot link -- e.g. clang accepting [-fopenmp]
   at compile time without libomp installed. Shared by the SIMD-flags and parallel-grid probes. *)
let probe_compiles ?(mode = `Compile) ~flags ~data () =
  with_temporaries (fun temp ->
      let src = temp (fun () -> Stdlib.Filename.temp_file "ocannl_cc_probe_" ".c") in
      let out = temp (fun () -> Stdlib.Filename.temp_file "ocannl_cc_probe_" ".out") in
      let log = temp (fun () -> Stdlib.Filename.temp_file "ocannl_cc_probe_" ".log") in
      try
        Stdio.Out_channel.write_all src ~data;
        let compile_only = match mode with `Compile -> "-c " | `Link -> "" in
        (* Quoted: [temp_file] inherits the system temp directory, which can contain whitespace (a
           custom TMPDIR, and routinely on Windows), and an unquoted path would split into arguments
           and fail the probe -- silently, since a failed probe is indistinguishable from a negative
           answer here (Codex P1 on PR #337). *)
        let cmd =
          Printf.sprintf "%s %s %s%s -o %s > %s 2>&1" (compiler_command ()) flags compile_only
            (Stdlib.Filename.quote src) (Stdlib.Filename.quote out) (Stdlib.Filename.quote log)
        in
        Stdlib.Sys.command cmd = 0
      with Stdlib.Sys_error _ | Unix.Unix_error _ -> false)

(* The flag that tells the compiler to target the host CPU. Its spelling is architecture-specific,
   and getting it wrong is worse than passing nothing: Apple clang accepts [-march=native] on arm64
   and *downgrades* the target with it -- 22 [__ARM_FEATURE_*] macros against 26 with no flag and 33
   with [-mcpu=native], losing [__ARM_FEATURE_FP16_VECTOR_ARITHMETIC] among them, so a machine with
   native 16-bit arithmetic looked like one without (gh-ocannl-516). On x86 the mistake runs the
   other way: [-mcpu=] is an alias for [-mtune=] there, which selects scheduling but not the ISA, so
   it would silently forgo AVX2.

   "auto" (the default) therefore asks the target which family it is in and then probes that
   family's spelling, falling back to no flag -- the compiler's own default target, which is the
   host on Apple and a portable baseline elsewhere. Any other config value is passed through
   verbatim, so [cc_backend_arch_flags=-march=native] restores the old behavior exactly. *)
let arch_flags =
  let probed =
    lazy
      (cached_probe ~name:"arch"
         ~compute:(fun () ->
           let is_arm =
             probe_compiles ~flags:""
               ~data:
                 "#if !defined(__aarch64__) && !defined(__arm__) && !defined(_M_ARM64)\n\
                  #error \"not ARM\"\n\
                  #endif\n\
                  int ocannl_arch_probe;\n"
               ()
           in
           let trivial = "int ocannl_arch_probe;\n" in
           let candidate = if is_arm then "-mcpu=native" else "-march=native" in
           if probe_compiles ~flags:candidate ~data:trivial () then candidate else "")
         ())
  in
  fun ?(probes = no_probes) () ->
    match Utils.get_global_arg ~default:"auto" ~arg_name:"cc_backend_arch_flags" with
    | "auto" -> Option.value_or_thunk probes.arch ~default:(fun () -> Lazy.force probed)
    (* The portable baseline, spelled as a word because a config source cannot carry an empty value
       (an empty setting means "unset"), and the `reproducible` profile has to be able to pin it. *)
    | "none" -> ""
    | flags -> flags

(* gh-ocannl-1682: gcc's x86 tunings (every [-mtune] a Zen or a recent Intel core selects, so
   [-march=native] on the fleet's x86 boxes and on CI's runners) set [avoid-fma-max-bits], which
   stops gcc from contracting [acc = acc + a * b] into an FMA when the add is a loop-carried
   accumulation of a width up to those bits -- a latency heuristic for one serial chain. So under
   gcc's own default [-ffp-contract=fast] the serial matmul loop rounds twice per step (measured on
   rog-nv-linux, gcc 15.2: [vmulps]/[vaddps]), while a tensorized seed's register tile, which spells
   its FMA explicitly ([Vector_spelling.vec_acc_fma]), rounds once; clang has no such heuristic and
   contracts both, so the two agreed on a Mac and not on Linux, and a [rounds:0] tune's trained
   values depended on which seed won the timing. With the heuristic off, contraction is decided by
   the expression alone, as under clang. Probed rather than assumed (clang rejects the parameter
   under [-Werror] as an unused argument), once per machine. The parameter is an empty answer
   wherever the compiler does not take it. *)
let fma_chain_param =
  let flag = "--param=avoid-fma-max-bits=0" in
  let probed =
    lazy
      (cached_probe ~name:"fma-chains"
         ~compute:(fun () ->
           if probe_compiles ~flags:("-Werror " ^ flag) ~data:"int ocannl_fma_chain_probe;\n" ()
           then flag
           else "")
         ())
  in
  fun () -> Lazy.force probed

(* Floating-point contraction beyond what the codegen selects explicitly (it emits `fmaf` where it
   wants an FMA): whether the compiler is free to fuse a*b+c on its own is compiler- and
   target-discretionary, so a reproducible run pins it off. "auto" (the default) passes no
   [-ffp-contract] flag, leaving the compiler's own default -- which is what every OCANNL release
   before gh-ocannl-559 did. Every mode but "off" also turns gcc's FMA-chain avoidance off
   ({!fma_chain_param}), so that what the compiler may contract does not depend on whether an
   accumulation is loop-carried; under "off" nothing is contracted and the parameter is moot. *)
let fp_contract_flag ?(probes = no_probes) () =
  let with_chains base =
    match (base, Option.value_or_thunk probes.fma_chain ~default:fma_chain_param) with
    | None, "" -> None
    | None, param -> Some param
    | Some flag, "" -> Some flag
    | Some flag, param -> Some (flag ^ " " ^ param)
  in
  match
    String.lowercase
      (String.strip (Utils.get_global_arg ~default:"auto" ~arg_name:"cc_backend_fp_contract"))
  with
  | "auto" -> with_chains None
  | "off" -> Some "-ffp-contract=off"
  | ("on" | "fast") as mode -> with_chains (Some ("-ffp-contract=" ^ mode))
  | other -> invalid_arg ("cc_backend_fp_contract: expected auto | off | on | fast, got " ^ other)

(* gh-ocannl-1457: whether the kernel compile pins contraction off, read off the floating-point
   flags in the order [kernel_compiler_flag_settings] passes them (the other settings name no
   contraction switch, and computing them would run the target probes). *)
let contraction_off ?probes () =
  Compiler_options.clang_contraction_off
    (List.concat_map
       (List.filter_opt [ fast_math_flag (); fp_contract_flag ?probes () ])
       ~f:(String.split ~on:' '))

(* gh-ocannl-164: explicit SIMD flags appended to the compiler invocation. The "auto" default probes
   in two stages (once per process, and once per machine via [cached_probe]). Stage 1 test-compiles
   a translation unit that #errors unless the target selected by [arch_flags] alone already defines
   __AVX2__ and __FMA__ — so the explicit flags never escalate the ISA beyond the configured target
   (a non-AVX2 x86 CPU under -march=native, or any ARM target, gets no flags and the generated code
   runs wherever the target does). Stage 2 verifies the compiler accepts the candidate flags
   themselves, preferring the variant with -ftree-vectorize (explicit, though -O3 usually implies
   it). Any other config value is passed through verbatim (empty disables). *)
let simd_flags =
  let probed =
    lazy
      (cached_probe ~name:"simd"
         ~compute:(fun () ->
           let compile ~flags ~data = probe_compiles ~flags ~data () in
           let guard =
             "#if !defined(__AVX2__) || !defined(__FMA__)\n\
              #error \"target lacks AVX2/FMA\"\n\
              #endif\n\
              int ocannl_simd_probe;\n"
           in
           let trivial = "int ocannl_simd_probe;\n" in
           if not (compile ~flags:(String.strip (arch_flags ())) ~data:guard) then ""
           else if compile ~flags:"-mavx2 -mfma -ftree-vectorize" ~data:trivial then
             "-mavx2 -mfma -ftree-vectorize"
           else if compile ~flags:"-mavx2 -mfma" ~data:trivial then "-mavx2 -mfma"
           else "")
         ())
  in
  fun ?(probes = no_probes) () ->
    match Utils.get_global_arg ~default:"auto" ~arg_name:"cc_backend_simd_flags" with
    | "auto" -> Option.value_or_thunk probes.simd ~default:(fun () -> Lazy.force probed)
    (* No SIMD flags, spelled as a word for the same reason as [arch_flags]' "none": a config source
       cannot carry an empty value. Whether the probe fires at all depends on what the toolchain's
       default target already exposes, which is a per-machine fact, so a run that must be
       machine-independent pins this rather than reasoning about which of the added flags could have
       changed a result. *)
    | "none" -> ""
    | flags -> flags

(* Pool-backed Grid rendering (docs/design/gh-ocannl-164.md): eligible outermost [Grid] loops render
   as chunked parallel loops on a process-global native pool -- libdispatch's [dispatch_apply] on
   macOS (blocks; no pool state in the compiled kernel), OpenMP elsewhere (libgomp/libomp is
   likewise process-global). The worker threads run pure C on raw kernel arguments; the OCaml
   runtime is never involved. "auto" probes what the configured compiler accepts, once per process
   (and once per machine, via [cached_probe]). *)
let parallel_grid_syntax_setting =
  let probed =
    lazy
      (let probe () =
         (* Probes link full executables: a compiler can accept the flags yet lack the runtime
            library at link time (clang without libomp), and the kernel command compiles and links
            in one step. *)
         let dispatch_src =
           "#include <dispatch/dispatch.h>\n\
            int main(void) {\n\
           \  dispatch_apply(1, DISPATCH_APPLY_AUTO, ^(size_t i) { (void)i; });\n\
           \  return 0;\n\
            }\n"
         in
         let omp_src =
           "int main(void) {\n\
           \  float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n\
            #pragma omp parallel for\n\
           \  for (int i = 0; i < 4; ++i) a[i] += 1.0f;\n\
           \  return (int)a[0] - 1;\n\
            }\n"
         in
         if probe_compiles ~mode:`Link ~flags:"" ~data:dispatch_src () then "dispatch"
         else if probe_compiles ~mode:`Link ~flags:"-fopenmp" ~data:omp_src () then "openmp"
         else "none"
       in
       let cached =
         cached_probe ~name:"parallel_grid"
           ~validate:(fun s -> Option.is_some (C_syntax.parallel_grid_of_string s))
           ~compute:probe ()
       in
       (* [validate] already rejected anything unparseable, so the probe's own vocabulary is the
          only remaining source. *)
       Option.value_exn ~message:"Cc_backend: unexpected parallel-grid probe result"
         (C_syntax.parallel_grid_of_string cached))
  in
  fun ?(probes = no_probes) () ->
    match C_syntax.explicit_parallel_grid () with
    | Some mode -> mode
    | None -> Option.value_or_thunk probes.parallel_grid ~default:(fun () -> Lazy.force probed)

(* gh-ocannl-516: whether the target has native fp16 arithmetic. Three states, and the middle one is
   the reason a boolean will not do:

   - [`None]: no [_Float16] at all. Half is emulated -- stored as uint16, computed through float. -
   [`Promoted]: the type exists and its arithmetic is correct, but the compiler implements it by
   promoting to float (x86-64 without AVX512-FP16). Better than bf16's explicit round-trips because
   the compiler owns the promotion and can keep values in registers, but there is no lane-count win,
   so the vector renderings and the cost model must not expect one. - [`Native]: genuine 16-bit
   vector arithmetic (ARMv8.2-FP16, AVX512-FP16) -- twice f32's lanes.

   All three are C-preprocessor facts, resolved when [cc] compiles a kernel, while the renderer
   decides what to emit in OCaml well before that. Probing the compiler once per process and
   carrying the answer in [hardware_limits] puts a target capability where target capabilities
   already live, and keeps a half kernel's body single-armed. *)
let fp16_arithmetic_of_string = function
  | "none" | "false" -> Some `None
  | "promoted" -> Some `Promoted
  | "native" | "true" -> Some `Native
  | _ -> None

let fp16_arithmetic_support =
  let probed =
    lazy
      (let cached =
         cached_probe ~name:"fp16"
           ~validate:(fun s -> Option.is_some (fp16_arithmetic_of_string s))
           ~compute:(fun () ->
             let flags = String.strip (arch_flags () ^ " " ^ simd_flags ()) in
             (* Vector arithmetic, not just the type: a target can define [__FLT16_MAX__] and still
                reject [_Float16] in a [vector_size] type. *)
             let typed =
               "#ifndef __FLT16_MAX__\n\
                #error \"no _Float16\"\n\
                #endif\n\
                typedef _Float16 ocannl_v8h __attribute__((vector_size(16)));\n\
                ocannl_v8h ocannl_fp16_probe(ocannl_v8h a, ocannl_v8h b, ocannl_v8h c) { return a \
                * b + c; }\n"
             in
             let native =
               "#if !defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(__AVX512FP16__)\n\
                #error \"fp16 arithmetic is promoted to float, not native\"\n\
                #endif\n\
                int ocannl_fp16_native_probe;\n"
             in
             if not (probe_compiles ~flags ~data:typed ()) then "none"
             else if probe_compiles ~flags ~data:native () then "native"
             else "promoted")
           ()
       in
       Option.value_exn ~message:"Cc_backend: unexpected fp16-arithmetic probe result"
         (fp16_arithmetic_of_string cached))
  in
  fun ?(probes = no_probes) () ->
    let setting =
      String.lowercase (Utils.get_global_arg ~default:"auto" ~arg_name:"cc_fp16_arithmetic")
    in
    if String.equal setting "auto" then
      Option.value_or_thunk probes.fp16 ~default:(fun () -> Lazy.force probed)
    else
      match fp16_arithmetic_of_string setting with
      | Some support -> support
      | None ->
          invalid_arg
            ("cc_fp16_arithmetic: expected auto | none | promoted | native, got " ^ setting)

let has_native_fp16_arithmetic () =
  match fp16_arithmetic_support () with `Native -> true | `Promoted | `None -> false

(* Whether the target the kernels are compiled for has 512-bit vectors, probed the same way as
   [simd_flags]' first stage: under the flags a kernel actually gets, and asserting rather than
   requesting, so the answer never escalates the ISA beyond the configured target.

   [BW] and [VL] alongside [F] because a 64-byte vector here is routinely a vector of 16-bit
   elements (narrow storage bridges through [ocannl_vec32h]/[ocannl_vec32u16]), which is what BW
   makes a single-instruction affair; VL is what the 128/256-bit forms of the same instructions
   need, and the emission mixes widths within one kernel. Every AVX-512 part that has ever shipped
   outside Xeon Phi has all three, so the conjunction costs nothing real and keeps the width from
   claiming hardware the narrow paths would then find missing. *)
let avx512_target =
  let probed =
    lazy
      (String.equal "true"
         (cached_probe ~name:"avx512"
            ~validate:(fun s -> String.equal s "true" || String.equal s "false")
            ~compute:(fun () ->
              let flags = String.strip (arch_flags () ^ " " ^ simd_flags ()) in
              let guard =
                "#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VL__)\n\
                 #error \"target lacks AVX-512 F/BW/VL\"\n\
                 #endif\n\
                 int ocannl_avx512_probe;\n"
              in
              if probe_compiles ~flags ~data:guard () then "true" else "false")
            ()))
  in
  fun () -> Lazy.force probed

(* Explicit SIMD width for [Vectorized] loops (gh-ocannl-164 follow-up): vector register bytes for
   the GCC/Clang vector-extension rendering in [C_syntax]. Auto (-1 or unset): 64 bytes where the
   target has AVX-512 (gh-ocannl-621 follow-up), 32 where the SIMD probe found AVX2, else 16 (NEON
   width; clang/gcc lower 16-byte vectors natively on ARM). 0 disables explicit emission
   (auto-vectorization pragmas remain).

   The 512-bit rung is measured, not inferred: on Zen 5 (Ryzen AI Max+ 395, gcc 15) the packed f32
   GEBP of [bin/narrow_gebp_bench] at n = 512 runs 225.7 GFLOP/s at 64 bytes against 130.5 at 32,
   f16 189.6 against 108.1 and bf16 140.6 against 95.1, with identical checksums. It is a default
   rather than a hint because the alternative -- a machine that has the registers using half of them
   -- is the more surprising of the two. Where 512-bit operation is not wanted (Intel server parts
   clock down under sustained 512-bit work in a way Zen 5 does not), pin [cc_vector_bytes=32]; and
   note the width is part of what a schedule-cache entry keys on, so flipping it re-tunes rather
   than replaying a crown chosen at the other width.

   Widening a *default* cannot narrow what already vectorizes: a loop too short to fill the wider
   vector degrades to the width it can fill rather than declining, see [vec_lanes_for] in
   [C_syntax]. *)
let auto_vector_bytes ?(probes = no_probes) () =
  (* Gated on the AVX2 stage having fired, so that [cc_backend_simd_flags=none] -- pinned by a run
     that must not depend on what this machine happens to have -- keeps answering 16 rather than
     acquiring a wider vector through the arch flag's back door. *)
  if not (String.is_substring (simd_flags ~probes ()) ~substring:"avx2") then 16
  else if Option.value_or_thunk probes.avx512 ~default:avx512_target then 64
  else 32

let vector_bytes_setting ?probes () =
  match Utils.registered_int ~arg_name:"cc_vector_bytes" with
  | n when n >= 0 -> n
  | _ -> auto_vector_bytes ?probes ()

(* The register file the kernels' target allocates vectors from (gh-ocannl-1285): its register count
   and native register width -- 32 x 64 bytes on AVX-512 (F and VL: VL is what gives the narrower
   forms the same 32), 16 x 32 on AVX/AVX2, 32 x 16 on AArch64 (NEON), 16 x 16 on any other target
   (SSE, and whatever the probe does not recognize, which then caps the register tile at tinyBLAS's
   AVX2 4 x 3 rather than risking a spill). Probed like [avx512_target], under the flags a kernel
   actually gets, so it describes the target the compiler allocates for rather than the host. *)
let native_vector_file =
  let probed =
    lazy
      (let parse s =
         match String.split s ~on:'x' with
         | [ regs; bytes ] -> (
             match (Int.of_string_opt regs, Int.of_string_opt bytes) with
             | Some r, Some b when r > 0 && b > 0 -> Some (r, b)
             | _ -> None)
         | _ -> None
       in
       let answer =
         cached_probe ~name:"vector_file"
           ~validate:(fun s -> Option.is_some (parse s))
           ~compute:(fun () ->
             let flags = String.strip (arch_flags () ^ " " ^ simd_flags ()) in
             let has cond =
               probe_compiles ~flags
                 ~data:
                   (Printf.sprintf
                      "#if !(%s)\n#error \"no\"\n#endif\nint ocannl_vector_file_probe;\n" cond)
                 ()
             in
             if has "defined(__AVX512F__) && defined(__AVX512VL__)" then "32x64"
             else if has "defined(__AVX__)" then "16x32"
             else if has "defined(__aarch64__) || defined(_M_ARM64)" then "32x16"
             else "16x16")
           ()
       in
       Option.value (parse answer) ~default:(16, 16))
  in
  fun () -> Lazy.force probed

(* The vector register file of the explicit-SIMD renderings: the configured [vector_bytes_setting]
   width, and how many registers of that width the kernels have -- config [cc_vector_registers], or
   (auto) the native count, scaled down where the configured vector is wider than a native register
   (the compiler splits it across [vector_bytes / native] registers, so a 32-byte vector on NEON
   costs two of its 32 and the file holds 16 of them); 0 when explicit SIMD is off. One value
   (gh-ocannl-1399), read by [hardware_limits.simd_vector] in the seeding and
   [C_syntax_config.vector_file] in the renderer, where [Register_tile.rn_cap] fits the register
   tile's columns to the count. Not a function of the width alone: a 16-byte file is 32 registers on
   NEON and 16 on SSE, and keying the cap on the width gave SSE NEON's 4 x 6 tile, which spills
   there (gh-ocannl-1285). *)
let vector_file_setting ?(probes = no_probes) () =
  let bytes = vector_bytes_setting ~probes () in
  let registers =
    match Utils.registered_int ~arg_name:"cc_vector_registers" with
    | n when n > 256 ->
        (* No vector register file has more than 64 registers; a count past that is a typo, and the
           register-tile arithmetic over it would overflow. *)
        raise
          (Utils.Invalid_config_value
             {
               key = "cc_vector_registers";
               value = Int.to_string n;
               expected = "-1 (auto) or a count from 0 to 256";
             })
    | n when n >= 0 -> n
    | _ ->
        if bytes <= 0 then 0
        else
          let registers, native_bytes =
            Option.value_or_thunk probes.native_vector_file ~default:native_vector_file
          in
          registers * native_bytes / Int.max native_bytes bytes
  in
  { Ir.Vector_file.bytes; registers }

(* Whether the kernel .so is a macOS bundle or an ELF/PE shared object. [Sys.os_type] does not tell
   the BSDs from Darwin, so this reads [Utils.host_is_darwin], the build target's answer, shared
   with the tests that gate on macOS (gh-ocannl-1741); it once shelled out to [uname] per kernel
   compile. *)
(* [-Wl,-Bsymbolic] on ELF (gh-ocannl-754): a kernel's references to its OWN builtins bind to its
   own definitions. Without it, a [-fPIC] call to a global function goes through the PLT and the
   dynamic linker resolves it FIRST against the executable — and the OCaml executable carries a host
   copy of the builtins ([arrayjit/lib/builtins.c], the [ir] library's foreign stubs) under the
   same names. The two copies share their source text but not their compilation: the host copy is
   built without the kernel's flags, and a builtin whose return type depends on the target's fp16
   mode ([HALF_T]) comes back through an integer register from one and a float register from the
   other, so the kernel reads whatever [xmm0] held — a half [uniform1] draw read as [-0.0] on the
   Linux CI leg while every C-side call of the very same [.so] was correct. macOS has no such
   interposition (two-level namespaces bind a bundle's references to the bundle), which is why it
   passed there; Windows DLLs resolve per module too.

   [-lm] on ELF (gh-ocannl-1045): the kernel names its math library instead of borrowing the host
   process's. Scalar [expf] resolves against the libm the OCaml executable links, but under
   [__FAST_MATH__] glibc declares [expf], [logf], ... as SIMD-callable and gcc vectorizes those
   calls into libmvec entry points ([_ZGVdN8v_expf]) -- a library nothing in the process loads, so
   the kernel died at dlopen on an undefined symbol. glibc's [libm.so] is a linker script,
   [GROUP ( libm.so.6 AS_NEEDED ( libmvec.so.1 ) )], so the kernel gains a dependency on libmvec
   exactly when it references a vector variant. That [cc_backend_fast_math]'s
   [-fno-finite-math-only] currently keeps gcc from defining the macro is an accident of spelling,
   not a guard: [test/operations/fast_math_libmvec] forces it back. Not for Darwin, where libm is
   part of libSystem and [-undefined dynamic_lookup] resolves against it, nor for Windows. Link
   flags reach no codegen identity: the emitted code is the same. *)
let kernel_link_flags =
  lazy
    (match Sys.os_type with
    | "Unix" ->
        if Utils.host_is_darwin then "-bundle -undefined dynamic_lookup"
        else "-shared -fPIC -Wl,-Bsymbolic -lm"
    | "Win32" | "Cygwin" -> "-shared"
    | _ -> "-shared -fPIC -Wl,-Bsymbolic -lm")

(* The flags every kernel compile passes after the compiler command (output, link and log
   redirections aside), each paired with the setting it comes from. One definition, because
   [test/operations/bridge_arm_coverage] preprocesses the retained kernel sources under them to read
   which bridge arm each kernel compiled into (gh-ocannl-1145): a reading under any other flags
   would describe a target no kernel was built for; and because a failed compile names the setting
   whose flag the toolchain rejects (gh-ocannl-1350, [toolchain_fault]). *)
let kernel_compiler_flag_settings () =
  let optimization_flag = "-O" ^ Int.to_string (optimization_level ()) in
  let arch_flag = String.strip (arch_flags ()) in
  let simd_flag = String.strip (simd_flags ()) in
  (* [-fopenmp] must also reach the link step (this command compiles and links); harmless for
     kernels without parallel Grid loops. *)
  let parallel_flag =
    match parallel_grid_syntax_setting () with
    | `Openmp -> Some "-fopenmp"
    | `Dispatch | `None -> None
  in
  [
    Some ("cc_backend_optimization_level", optimization_flag);
    Option.some_if (not (String.is_empty arch_flag)) ("cc_backend_arch_flags", arch_flag);
    Option.some_if (not (String.is_empty simd_flag)) ("cc_backend_simd_flags", simd_flag);
    Option.map (fast_math_flag ()) ~f:(fun flag -> ("cc_backend_fast_math", flag));
    (* AFTER [-ffast-math], which itself sets contraction to fast: clang documents that the last of
       the two wins, so the explicit knob has to come last or [cc_backend_fp_contract=off] would
       silently do nothing in the one combination where it is load-bearing (Codex P2 on PR #291).
       [contraction_off] below reads this same order. *)
    Option.map (fp_contract_flag ()) ~f:(fun flag -> ("cc_backend_fp_contract", flag));
    Option.map parallel_flag ~f:(fun flag -> ("cc_parallel_grid", flag));
  ]
  |> List.filter_opt

let kernel_compiler_flags () =
  String.concat ~sep:" " (List.map (kernel_compiler_flag_settings ()) ~f:snd)
