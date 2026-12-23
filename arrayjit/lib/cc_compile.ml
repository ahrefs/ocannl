open Base
module Lazy = Utils.Lazy
open Ir

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_CC_BACKEND=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_CC_BACKEND"]

module Translation_units = struct
  let count = Stdlib.Atomic.make 0
  let record n = ignore (Stdlib.Atomic.fetch_and_add count n : int)
end

let translation_units_compiled () = Stdlib.Atomic.get Translation_units.count

type library = {
  lib : (Dl.library[@sexp.opaque]);
  libname : string;
  bytes : int;
      (** The library file's size as compiled, its weight in the kernel code cache (gh-ocannl-1525).
      *)
}
[@@deriving sexp_of]

let compile_failure_detail ~exit_code ~source_note ~command ~compiler_output =
  Printf.sprintf
    "OCANNL cc backend: generated code failed to compile (exit code %d).\n\
     %s\n\
     Compilation command: %s\n\
     Compiler output:\n\
     %s"
    exit_code
    (C_syntax.codegen_bug_claim ~artifact:source_note)
    command compiler_output

(* A compiler process a multi-unit compile starts: allocated before the start, so that the store
   recording a started process allocates nothing and cannot be interrupted. *)
type compiler_slot = {
  mutable channel : Stdlib.out_channel;
  mutable pid : int;
  mutable running : bool;
}

(* Reaps a compiler an unwind found still running; safe to repeat after an interruption. Through
   [close_process_out] while the process is registered; by its pid once an interrupted close has
   already taken it out of the table. *)
(* Returns once the process has exited and been waited for, or was never this process's child to
   wait for ([ECHILD]); a signal interrupting the wait ([EINTR]) is not an exit. *)
let rec wait_for_exit pid =
  match Unix.waitpid [] pid with
  | _ -> ()
  | exception Unix.Unix_error (Unix.EINTR, _, _) -> wait_for_exit pid
  | exception Unix.Unix_error (Unix.ECHILD, _, _) -> ()

let reap_pending slot =
  if slot.running then (
    (match Unix.close_process_out slot.channel with
    | _ -> ()
    | exception Unix.Unix_error (Unix.EBADF, _, _) when slot.pid > 0 -> wait_for_exit slot.pid
    | exception Unix.Unix_error _ -> ());
    slot.running <- false)

(* gh-ocannl-1350: a kernel compile can fail for a reason that has nothing to do with the generated
   code -- an explicit [cc_backend_arch_flags] the compiler does not know, a
   [cc_backend_compiler_command] that names no compiler, a broken local toolchain -- and the report
   would still call it a bug in OCANNL. So a failed compile first compiles a trivial kernel the same
   way: the same command, flags and link flags. If that fails too, the configuration is at fault,
   and narrowing it down costs a few more probes: the command alone with the link flags, then each
   setting's flag on its own. Asking the toolchain rather than reading its stderr keeps this
   independent of which compiler is installed and how it words its errors. Failures are the rare
   path, but an autotune search can fail many candidates, so the diagnosis is computed once per
   process per configuration. *)
type toolchain_probe = Probe_compiles | Probe_fails of { command : string; output : string }

let probe_kernel_toolchain ~flags =
  (* Every temporary is allocated inside the guard, and only the allocated ones are removed: a temp
     directory that fails here (full, gone) must leave the original rejection standing. *)
  Cc_toolchain.with_temporaries (fun temp ->
      let temp suffix = temp (fun () -> Stdlib.Filename.temp_file "ocannl_cc_toolchain_" suffix) in
      try
        let src = temp ".c" in
        let lib = temp Utils.dynamic_library_extension in
        let log = temp ".log" in
        (* The command must write its output, not merely exit 0, so the placeholder goes first. *)
        Stdlib.Sys.remove lib;
        Stdio.Out_channel.write_all src ~data:"int ocannl_toolchain_probe(void) { return 0; }\n";
        let command =
          Printf.sprintf "%s %s %s -o %s %s"
            (Cc_toolchain.compiler_command ())
            (Stdlib.Filename.quote src) flags (Stdlib.Filename.quote lib)
            (Lazy.force Cc_toolchain.kernel_link_flags)
        in
        if
          Stdlib.Sys.command (Printf.sprintf "%s > %s 2>&1" command (Stdlib.Filename.quote log)) = 0
          && Stdlib.Sys.file_exists lib
        then Some Probe_compiles
        else
          let output =
            try Stdio.In_channel.read_all log
            with Stdlib.Sys_error _ -> "(unable to read probe output)"
          in
          Some (Probe_fails { command; output })
      with Stdlib.Sys_error _ | Unix.Unix_error _ -> None)

type toolchain_fault = {
  culprits : (string * string) list;
      (** The settings the probes isolate, each with the value the compile passed for it. *)
  alone : bool;  (** Whether each culprit fails on its own, rather than only in combination. *)
  probe_command : string;
  probe_output : string;
}

let diagnose_toolchain () =
  let flag_settings = Cc_toolchain.kernel_compiler_flag_settings () in
  let fails ~flags =
    match probe_kernel_toolchain ~flags with Some (Probe_fails _) -> true | _ -> false
  in
  (* A probe that could not even run (no temp directory) attributes nothing: the generated code
     keeps the blame, as it did before. *)
  match probe_kernel_toolchain ~flags:(Cc_toolchain.kernel_compiler_flags ()) with
  | None | Some Probe_compiles -> None
  | Some (Probe_fails { command = probe_command; output = probe_output }) ->
      let culprits, alone =
        if fails ~flags:"" then
          let command =
            match Utils.get_global_arg ~default:"" ~arg_name:"cc_backend_compiler_command" with
            | "" -> Cc_toolchain.compiler_command () ^ " (unset: resolved from `ocamlc -config`)"
            | command -> command
          in
          ([ ("cc_backend_compiler_command", command) ], true)
        else
          match List.filter flag_settings ~f:(fun (_, flag) -> fails ~flags:flag) with
          | [] -> (flag_settings, false)
          | culprits -> (culprits, true)
      in
      Some { culprits; alone; probe_command; probe_output }

let toolchain_fault =
  let mutex = Stdlib.Mutex.create () in
  let diagnoses = Hashtbl.create (module String) in
  fun () ->
    let key =
      String.concat ~sep:"\000"
        [
          Cc_toolchain.compiler_command ();
          (* What the command resolves to: an executable replaced in place, or a PATH change, is
             another toolchain under the same spelling. *)
          Cc_toolchain.compiler_executable_identity (Cc_toolchain.compiler_command ());
          Cc_toolchain.kernel_compiler_flags ();
          Lazy.force Cc_toolchain.kernel_link_flags;
        ]
    in
    Stdlib.Mutex.protect mutex (fun () ->
        Hashtbl.find_or_add diagnoses key ~default:diagnose_toolchain)

let toolchain_failure_detail { culprits; alone; probe_command; probe_output } ~exit_code ~command
    ~compiler_output =
  let named =
    String.concat ~sep:", "
      (List.map culprits ~f:(fun (setting, value) -> Printf.sprintf "%s (%S)" setting value))
  in
  Printf.sprintf
    "OCANNL cc backend: the C toolchain configuration fails to compile even a trivial kernel, so \
     the generated code is not what failed (exit code %d).\n\
     %s: %s\n\
     Probe command: %s\n\
     Probe output:\n\
     %s\n\
     Kernel compilation command: %s\n\
     Kernel compiler output:\n\
     %s"
    exit_code
    (if alone then "The setting the toolchain rejects"
     else "No single setting fails alone; the toolchain rejects these together")
    named probe_command probe_output command compiler_output

(* gh-ocannl-1717: a library the compiler built can be refused at [dlopen] for reasons that are not
   the kernel's. A symbol nothing supplies is OCANNL's link bug (gh-ocannl-1077), but macOS refuses
   a library whose code signature it does not accept -- observed transiently under load, the rerun
   passing -- and a library removed by something outside this process between the compile and the
   load is not found at all. Reporting those as a symbol bug sends triage after a defect that does
   not exist. The text decides the signing class: dyld names the code signature in every such
   refusal. Presence decides the missing class, never the text: dyld's report of a signing refusal
   also lists a candidate path it found no file at, and a missing DEPENDENCY reads like a missing
   file in every loader. *)
type load_refusal = Load_defect | Code_signing_refusal | Library_missing
[@@deriving sexp_of, equal]

let classify_load_refusal ~library_present dlerror =
  let text = String.lowercase dlerror in
  let says substring = String.is_substring text ~substring in
  if says "code signature" || says "disallowed by system policy" then Code_signing_refusal
  else if not library_present then Library_missing
  else Load_defect

let load_refusal_severity = function
  | Load_defect -> Schedule_outcome.Compiler_bug
  | Code_signing_refusal | Library_missing -> Schedule_outcome.Environment

(* gh-ocannl-1728: a code-signing refusal is retried once, after a short pause, in the same process.
   Measured on arm64 macOS 27 first: dyld keeps no verdict on a path it refused, so once the cause
   is gone, a reload 50 ms or 500 ms later loads. That held both for a library re-signed in place
   and for an unchanged file whose system-policy refusal (a quarantine attribute, reading "not valid
   for use in process: library load disallowed by system policy" as the transient refusal did) was
   lifted. A library the policy keeps refusing (an unsigned one) is refused again, so the retry only
   costs a persistent refusal the pause. The other classes are not retried: a missing library stays
   missing, and a link defect is deterministic. *)
let signing_retry_pause = 0.5

type 'lib load_outcome =
  | Loaded of 'lib
  | Loaded_on_retry of { lib : 'lib; first_dlerror : string }
  | Refused of { refusal : load_refusal; dlerror : string; first_dlerror : string option }

let load_retrying_signing_refusal ~load ~pause ~library_present =
  let classify dlerror = classify_load_refusal ~library_present:(library_present ()) dlerror in
  match load () with
  | Ok lib -> Loaded lib
  | Error dlerror -> (
      match classify dlerror with
      | Code_signing_refusal -> (
          pause ();
          match load () with
          | Ok lib -> Loaded_on_retry { lib; first_dlerror = dlerror }
          | Error retry_dlerror ->
              Refused
                {
                  refusal = classify retry_dlerror;
                  dlerror = retry_dlerror;
                  first_dlerror = Some dlerror;
                })
      | (Load_defect | Library_missing) as refusal ->
          Refused { refusal; dlerror; first_dlerror = None })

external reraise : exn -> 'a = "%reraise"

let[@inline never] close_dl_handle_quietly handle =
  try Dl.dlclose ~handle with Dl.DL_error _ -> ()

(* What one [compile_source] owns, and [release_owned] gives back however the compilation ends
   (gh-ocannl-1197, gh-ocannl-2850): a slot per temporary file -- the sources, the compilers' logs,
   the objects, the library -- the compiler processes, and the loaded library until its finaliser
   takes it over. A step that disposes of one itself empties its slot, so nothing is released
   twice. *)
type owned = {
  mutable files : string ref list;
  mutable compilers : compiler_slot list;
  mutable loaded : Dl.library option;
}

(* The slot is owned before the file exists, as in [with_temporaries]. *)
let own_file owned make =
  let slot = ref "" in
  owned.files <- slot :: owned.files;
  slot := make ();
  slot

let release_owned owned =
  List.iter owned.compilers ~f:reap_pending;
  (match owned.loaded with
  | None -> ()
  | Some handle ->
      owned.loaded <- None;
      close_dl_handle_quietly handle);
  List.iter owned.files ~f:Cc_toolchain.remove_slot

(* A source or the library of one compilation. [slot] owns a temporary one; [None] is a file in
   [build_files/], which outlives the compilation: under debug files the source is a private copy
   there, kept on a failed compile and removed once the library is loaded, and library output or
   debug files keep the library there (gh-ocannl-1247, gh-ocannl-1335). *)
type compile_file = { path : string; slot : string ref option }

let remove_temporaries files =
  Cc_toolchain.remove_slots (List.filter_map files ~f:(fun file -> file.slot))

(* A finished compile: its exit code, the command a failure reports, the slot of the log holding its
   output, and the source a failure names. *)
type compiler_run = { exit_code : int; command : string; log : string ref; source_note : string }

(* The steps of [c_compile_and_load], in order. One module, so that [cc_compile_interrupt] sweeps
   every step by its prefix. *)
module Compile_steps = struct
  (* The library's path, with the file [temp_library_file] put there removed: the compiler must
     write it. *)
  let name_library owned ~run_id ~retain_debug base_name =
    let library_requested =
      Utils.get_global_flag ~default:false ~arg_name:"output_dlls_in_build_directory"
    in
    let library =
      if retain_debug || library_requested then
        (* Kept beside the kernel's [build_files/] source, named apart per process as well as per
           compile, since concurrent processes of one executable share that directory
           (gh-ocannl-1247). *)
        { path = Utils.kept_library_file ~run_id base_name; slot = None }
      else
        (* Named after its owner: where the removal after the load fails -- Windows, for a routine
           alive at exit -- a later process's first temporary-library allocation removes it once
           this process is gone (gh-ocannl-1268, gh-ocannl-2710). The slot stays populated past the
           placeholder removal below: the compiler writes the library to this path. *)
        let slot = own_file owned (fun () -> Utils.temp_library_file ~run_id base_name) in
        { path = !slot; slot = Some slot }
    in
    (try Stdlib.Sys.remove library.path with Stdlib.Sys_error _ -> ());
    library

  let source_note source =
    match source.slot with
    | None -> "the generated .c file at " ^ source.path
    | Some _ ->
        "the generated .c file (this compile removed its temporary copy; rerun with \
         --ocannl_output_debug_files_in_build_directory=true to keep it)"

  let temp_file owned suffix =
    own_file owned (fun () -> Stdlib.Filename.temp_file "ocannl_cc_" suffix)

  let%track7_sexp compile_whole owned ~library source =
    let log = temp_file owned ".log" in
    (* Underscored for a build that traces this scope but not its locals. *)
    let _command : string =
      (* Quoted for the same reason as the probes': these paths sit under the build or the system
         temp directory, either of which can contain whitespace, and an unquoted one splits into
         arguments and fails every compile with a "this is a bug in OCANNL" report against a command
         the shell never saw whole. *)
      Printf.sprintf "%s %s %s -o %s %s > %s 2>&1"
        (Cc_toolchain.compiler_command ())
        (Stdlib.Filename.quote source.path)
        (Cc_toolchain.kernel_compiler_flags ())
        (Stdlib.Filename.quote library.path)
        (Lazy.force Cc_toolchain.kernel_link_flags)
        (Stdlib.Filename.quote !log)
    in
    (* Debug: log the command if debugging is enabled *)
    [%log3 "command", _command];
    let _exit_code : int = Stdlib.Sys.command _command in
    (* The compiler was the source's only reader: without debug files nothing else needs it. *)
    remove_temporaries [ source ];
    { exit_code = _exit_code; command = _command; log; source_note = source_note source }

  (* gh-ocannl-1603: several translation units, each compiled to an object by its own compiler
     process, all at once, then linked into the one library. Everything a process needs is prepared
     before the first starts. *)
  let%track7_sexp compile_units owned ~library sources =
    let start command =
      let slot = { channel = Stdlib.stdout; pid = -1; running = false } in
      owned.compilers <- slot :: owned.compilers;
      match Unix.open_process_out command with
      | process ->
          slot.channel <- process;
          slot.running <- true;
          slot.pid <- Unix.process_out_pid process;
          Some slot
      | exception Unix.Unix_error _ -> None
    in
    let reap slot =
      let status = Unix.close_process_out slot.channel in
      slot.running <- false;
      match status with Unix.WEXITED rc -> rc | Unix.WSIGNALED _ | Unix.WSTOPPED _ -> 255
    in
    let units =
      List.map sources ~f:(fun source ->
          let obj = temp_file owned ".o" in
          let log = temp_file owned ".log" in
          let command =
            Printf.sprintf "%s -c %s %s -fPIC -o %s > %s 2>&1"
              (Cc_toolchain.compiler_command ())
              (Stdlib.Filename.quote source.path)
              (Cc_toolchain.kernel_compiler_flags ())
              (Stdlib.Filename.quote !obj) (Stdlib.Filename.quote !log)
          in
          [%log3 "command", command];
          (source, obj, log, command))
    in
    let started = List.map units ~f:(fun (_, _, _, command) -> start command) in
    let exits =
      List.map started ~f:(function
        | None -> 127
        | Some slot -> ( try reap slot with Unix.Unix_error _ -> 255))
    in
    Translation_units.record (List.length units);
    remove_temporaries sources;
    let objs = List.map units ~f:(fun (_, obj, _, _) -> obj) in
    match List.find (List.zip_exn units exits) ~f:(fun (_, rc) -> rc <> 0) with
    | Some ((source, _, log, command), exit_code) ->
        Cc_toolchain.remove_slots
          (objs
          @ List.filter_map units ~f:(fun (_, _, other, _) ->
              Option.some_if (not (phys_equal other log)) other));
        { exit_code; command; log; source_note = source_note source }
    | None ->
        Cc_toolchain.remove_slots (List.map units ~f:(fun (_, _, log, _) -> log));
        let log = temp_file owned ".log" in
        let command =
          Printf.sprintf "%s %s %s -o %s %s > %s 2>&1"
            (Cc_toolchain.compiler_command ())
            (String.concat ~sep:" " (List.map objs ~f:(fun slot -> Stdlib.Filename.quote !slot)))
            (Cc_toolchain.kernel_compiler_flags ())
            (Stdlib.Filename.quote library.path)
            (Lazy.force Cc_toolchain.kernel_link_flags)
            (Stdlib.Filename.quote !log)
        in
        [%log3 "command", command];
        let exit_code = Stdlib.Sys.command command in
        Cc_toolchain.remove_slots objs;
        { exit_code; command; log; source_note = source_note (List.hd_exn sources) }

  let run_compiler owned ~library sources =
    match sources with
    | [ source ] -> compile_whole owned ~library source
    | _ -> compile_units owned ~library sources

  let remove_library library =
    match library.slot with None -> () | Some slot -> Cc_toolchain.remove_slot slot

  (* Raises the typed rejection of a compile that exited non-zero. *)
  let classify_failure ~library run =
    let compiler_output =
      try Stdio.In_channel.read_all !(run.log)
      with Stdlib.Sys_error _ -> "(unable to read compiler output)"
    in
    Cc_toolchain.remove_slot run.log;
    (* A compiler can exit non-zero after writing part of its output. *)
    remove_library library;
    (* gh-ocannl-1350: before blaming the generated code, ask whether this toolchain configuration
       compiles anything at all. *)
    match toolchain_fault () with
    | Some fault ->
        raise
          (Schedule_outcome.Cause_at
             ( Schedule_outcome.Backend_compile,
               Schedule_outcome.Backend_rejected
                 {
                   backend = Cc_toolchain.name;
                   stage = Schedule_outcome.toolchain_stage;
                   severity = Schedule_outcome.Configuration;
                   detail =
                     toolchain_failure_detail fault ~exit_code:run.exit_code ~command:run.command
                       ~compiler_output;
                 } ))
    | None ->
        (* A header the compiler could not open is the toolchain's fault, and fails every kernel
           alike: it propagates untyped rather than as a decline of this kernel
           (ahrefs/ocannl#1387). Asked only after the probe, which can name a setting that injects
           the header (an [-include] in the flags); a header only the generated code includes is
           this case. *)
        if C_syntax.missing_include compiler_output then
          failwith
            (Printf.sprintf
               "OCANNL cc backend: the compiler could not open a header (exit code %d); check the \
                C compiler installation.\n\
                Compilation command: %s\n\
                Compiler output:\n\
                %s"
               run.exit_code run.command compiler_output);
        let detail =
          compile_failure_detail ~exit_code:run.exit_code ~source_note:run.source_note
            ~command:run.command ~compiler_output
        in
        raise
          (Schedule_outcome.Cause_at
             ( Schedule_outcome.Backend_compile,
               Schedule_outcome.Backend_rejected
                 {
                   backend = Cc_toolchain.name;
                   stage = "compiler";
                   severity = Schedule_outcome.Compiler_bug;
                   detail;
                 } ))

  (* All three post-compile host-boundary failures are typed, uncontainable link rejections. *)
  let reject_link ~library ?(severity = Schedule_outcome.Compiler_bug) stage detail =
    (* Cleanup must not replace the typed rejection: [remove_slot] swallows its own failure. *)
    remove_library library;
    raise
      (Schedule_outcome.Cause_at
         ( Schedule_outcome.Backend_link,
           Schedule_outcome.Backend_rejected
             { backend = Cc_toolchain.name; stage; severity; detail } ))

  (* A successful compiler must produce its artifact. A missing library says nothing about the
     candidate's schedule, so keep it fatal under permissive classification (gh-ocannl-1142); nor
     about the code, so it is the environment's refusal (gh-ocannl-1717) -- seen on a loaded host,
     the rerun passing. Wait a moment for the file to be fully written on success. *)
  let wait_for_artifact ~library run =
    let start_time = Unix.gettimeofday () in
    let timeout =
      Float.of_string
      @@ Utils.get_global_arg ~default:"10.0" ~arg_name:"cc_backend_post_compile_timeout"
    in
    while not (Stdlib.Sys.file_exists library.path) do
      let elapsed = Unix.gettimeofday () -. start_time in
      if Float.(elapsed > timeout) then
        reject_link ~library ~severity:Schedule_outcome.Environment
          Schedule_outcome.artifact_missing_stage
          (Printf.sprintf
             "Cc_backend.c_compile_and_load: compiled library %s not found after successful \
              compilation (timeout %g seconds).\n\
              This is an environment refusal, not a defect in the generated code: the compiler \
              exited successfully, but its output did not appear in time -- typically a loaded \
              host or a slow filesystem. Rerunning usually succeeds; a filesystem that is always \
              slow needs a larger cc_backend_post_compile_timeout.\n\
              Compilation command: %s"
             library.path timeout run.command);
      Unix.sleepf 0.001
    done

  (* Signing is a host/toolchain prerequisite, not a schedule constraint (gh-ocannl-1142). Expected
     to succeed on MacOS only. The step runs only because the user asked for it, so its failure is
     the setting's: a [Configuration] rejection, rendered as a user error naming the setting
     (gh-ocannl-1728), not a report of a bug in OCANNL. *)
  let verify_signature ~library run =
    let verify_codesign =
      Utils.get_global_flag ~default:false ~arg_name:"cc_backend_verify_codesign"
    in
    if verify_codesign then
      let null_device = if Sys.win32 then "nul" else "/dev/null" in
      let command =
        Printf.sprintf "codesign -s - %s > %s 2>&1" (Stdlib.Filename.quote library.path) null_device
      in
      let rc = Stdlib.Sys.command command in
      if rc <> 0 then
        reject_link ~library ~severity:Schedule_outcome.Configuration
          Schedule_outcome.codesign_stage
          (Printf.sprintf
             "OCANNL cc backend: the code-signing step that cc_backend_verify_codesign=true \
              requests failed (exit code %d) for library %s.\n\
              This is a configuration problem, not a defect in OCANNL or in the generated code: \
              the setting runs the codesign tool on each compiled library, and that tool failed. \
              Check that codesign is available and works on this host (it ships with the macOS \
              developer tools; other hosts have none), or turn the step off with \
              cc_backend_verify_codesign=false (the default).\n\
              Codesign command: %s\n\
              Compilation command: %s"
             rc library.path command run.command)

  (* Note: RTLD_DEEPBIND not available on MacOS. A load failure is typed at [Backend_link]
     (gh-ocannl-1077), and [Schedule_outcome.protect] makes it fatal rather than a candidate
     decline. The object compiled, so what the loader refuses -- typically a symbol neither the link
     line nor the process supplies -- is OCANNL's link bug, unless {!classify_load_refusal} finds
     the host refusing the library itself (gh-ocannl-1717). A code-signing refusal is retried once
     ({!load_retrying_signing_refusal}, gh-ocannl-1728). *)
  let load_library owned ~library ~openmp run =
    let load () =
      match Dl.dlopen ~filename:library.path ~flags:[ RTLD_NOW ] with
      | exception Dl.DL_error dlerror -> Error dlerror
      | handle -> (
          try
            (* Record ownership immediately after [Dl.dlopen] returns, before constructing [Ok],
               [Loaded], or [Loaded_on_retry] or logging a retry. If an interrupt fires while
               allocating [Some handle], [owned.loaded] is still [None] and the handler closes
               [handle] without allocating before re-raising. *)
            if not openmp then owned.loaded <- Some handle;
            Ok handle
          with exn ->
            (if not openmp then
               match owned.loaded with Some _ -> () | None -> close_dl_handle_quietly handle);
            reraise exn)
    in
    match
      load_retrying_signing_refusal ~load
        ~pause:(fun () -> Unix.sleepf signing_retry_pause)
        ~library_present:(fun () -> Stdlib.Sys.file_exists library.path)
    with
    | Loaded lib -> lib
    | Loaded_on_retry { lib; first_dlerror } ->
        Stdio.eprintf
          "OCANNL cc backend: the host's code-signing policy refused library %s, which then loaded \
           on a retry after %g s (an environment refusal, gh-ocannl-1728).\n\
           First dlerror: %s\n\
           %!"
          library.path signing_retry_pause first_dlerror;
        lib
    | Refused { refusal; dlerror; first_dlerror } ->
        let retry_note =
          match first_dlerror with
          | None -> ""
          | Some first ->
              Printf.sprintf
                "The load was retried once, %g s after a code-signing refusal; the dlerror below \
                 is the retry's.%s\n"
                signing_retry_pause
                (if String.equal first dlerror then "" else "\nFirst dlerror: " ^ first)
        in
        let verdict =
          match refusal with
          | Load_defect ->
              Printf.sprintf
                "This is a bug in OCANNL: the kernel references a symbol, or a library, that \
                 neither its link line nor the process supplies. Please file an issue with %s"
                run.source_note
          | Code_signing_refusal ->
              "This is an environment refusal, not a defect in the generated code: the host's \
               code-signing policy refused the library the compiler built, on a reload too. Seen \
               transiently on a loaded host, where rerunning succeeds; if it persists, check that \
               the toolchain signs what it links (cc_backend_verify_codesign=true signs each \
               library ad hoc)."
          | Library_missing ->
              "This is an environment refusal, not a defect in the generated code: the library the \
               compiler built was gone by the time it was loaded -- something outside this process \
               removed it, such as a temporary-directory cleaner. Rerunning usually succeeds."
        in
        let severity = load_refusal_severity refusal in
        let detail =
          Printf.sprintf
            "OCANNL cc backend: the compiled kernel failed to load (dlopen).\n\
             %s\n\
             %sdlerror: %s\n\
             Compilation command: %s"
            verdict retry_note dlerror run.command
        in
        reject_link ~library ~severity Schedule_outcome.dlopen_stage detail

  (* Counts the loaded library and hands it to its finaliser, or to nothing under OpenMP; ownership
     of the mapping leaves [owned] here. *)
  let register owned ~library ~openmp ~sources lib =
    (* A path that is already gone counts as removed: a retry could only hit whoever holds the freed
       name now. *)
    let removed path =
      try
        Unix.unlink path;
        true
      with
      | Unix.Unix_error (Unix.ENOENT, _, _) -> true
      | Unix.Unix_error _ -> false
    in
    let remove path = ignore (removed path : bool) in
    (* Loaded: a debug run's private source copy has served its purpose, the informational
       [build_files/] copy being the one a reader looks at. *)
    List.iter sources ~f:(fun source -> if Option.is_none source.slot then remove source.path);
    let bytes = try (Unix.stat library.path).st_size with Unix.Unix_error _ -> 0 in
    let result = { lib; libname = library.path; bytes } in
    (* The kernel now executes from the mapping, not from the path. POSIX unlinks a mapped file's
       name and keeps the mapping alive; Windows refuses to delete a mapped DLL, and then the
       removal waits for the unload below, if one happens before exit. Either outcome is safe, so
       the code does not ask which platform it is on. Only a removal that failed is retried: once
       the name is gone, another process's [temp_file] may own it. *)
    let removal_pending =
      match library.slot with
      | None -> false
      | Some slot ->
          if removed library.path then (
            slot := "";
            false)
          else true
    in
    (* gh-ocannl-550: counted right after registering the unload below, next to the unload the
       OpenMP arm deliberately does not perform, so the census reports the mapping as live for as
       long as it really is. *)
    (if openmp then
       (* Never dlclose kernels built with -fopenmp: unloading an object whose parallel regions
          executed is a documented GOMP restriction -- libgomp's pool threads can retain references
          into it, and the dlclose can drop libgomp itself (loaded only as this object's dependency)
          under its parked workers. Observed as a SIGSEGV shortly after a routine was collected
          (ubuntu CI, PR #97). Leak the mapping instead; kernels are small. A Windows library whose
          removal is pending therefore stays on disk until a later process's first temporary-library
          allocation sweeps it (gh-ocannl-1268, gh-ocannl-2710): nothing unmaps it before exit. *)
       ()
     else
       let%track7_sexp finalize (lib : library) : unit =
         Dl.dlclose ~handle:lib.lib;
         (* After the unload, never before: Windows deletes a DLL only once nothing maps it. OCaml
            runs no finalisers at exit, so on Windows only a routine collected before exit gets its
            library removed here; the rest wait for a later process's first temporary-library
            allocation sweep (gh-ocannl-1268, gh-ocannl-2710). *)
         if removal_pending then remove lib.libname;
         Alloc_census.count_module_unloaded ()
       in
       Stdlib.Gc.finalise finalize result);
    (* Zero allocations from here to return: ownership of the mapping (and any Windows-pending
       library removal) now belongs to [result]. *)
    Alloc_census.count_module_loaded ();
    owned.loaded <- None;
    (match library.slot with None -> () | Some slot -> slot := "");
    result
end

let%track7_sexp c_compile_and_load owned ~name:(base_name : string) ~run_id ~retain_debug sources =
  (* The pool restriction (gh-ocannl-530) must be in force before the first [-fopenmp] kernel is
     dlopened, not merely before its first parallel region: libgomp computes its default team size
     from the affinity mask in its ELF/PE constructor, which runs at dlopen. Forced unconditionally
     — the decision itself no-ops under [`Dispatch]/[`None], and re-reading the syntax setting here
     would re-scan argv per kernel compile just to guard an already-memoized force. *)
  ignore (Lazy.force Cc_pool.pool_restriction : Utils.Cpu_topology.pool_decision);
  let library = Compile_steps.name_library owned ~run_id ~retain_debug base_name in
  let run = Compile_steps.run_compiler owned ~library sources in
  if run.exit_code <> 0 then Compile_steps.classify_failure ~library run
  else Cc_toolchain.remove_slot run.log;
  Compile_steps.wait_for_artifact ~library run;
  Compile_steps.verify_signature ~library run;
  let openmp = Poly.equal (Cc_toolchain.parallel_grid_syntax_setting ()) `Openmp in
  let lib = Compile_steps.load_library owned ~library ~openmp run in
  Compile_steps.register owned ~library ~openmp ~sources lib

(* [sources]: one translation unit, compiled as [<name>.c]; or several (gh-ocannl-1603), compiled as
   [<name>.tu<k>.c] and linked into one library. Owns every temporary file and compiler process from
   the first source creation through library load (gh-ocannl-2850): under
   [output_debug_files_in_build_directory], writes the informational [build_files/<name>.c] and a
   private compilation copy beside it ([Utils.owned_artifact_file], gh-ocannl-1335) so a failed
   compile keeps the exact source its report names while leaving nothing in the system temp
   directory. *)
let compile_source ~name ~part sources =
  (* The run id makes every library path unique within the process, even once the file is gone. A
     dynamic loader (glibc, dyld, LoadLibrary) answers a [dlopen] of a path it already has mapped
     with that mapping, without reading the file; the library is unlinked while still mapped and
     [Dl.dlclose] need not unload it, so a later [temp_file] landing on the freed name would
     otherwise run the earlier kernel. *)
  let run_id = Utils.get_global_run_id () in
  let retain_debug = Utils.settings.output_debug_files_in_build_directory in
  let owned = { files = []; compilers = []; loaded = None } in
  let write_file path data =
    Utils.with_acquired
      ~acquire:(fun () -> Stdlib.open_out path)
      ~release:Stdlib.close_out_noerr
      (fun oc ->
        Stdlib.output_string oc data;
        (* Checked close on the success path so a delayed write failure raises instead of handing a
           truncated source to the compiler; [close_out_noerr] in [~release] is an idempotent no-op
           once closed and closes the channel on unwind. *)
        Stdlib.close_out oc)
  in
  let write unit_suffix source =
    let suffix = part ^ unit_suffix in
    if retain_debug then (
      let info_path =
        Utils.routine_artifact_path ~suffix ~extension:Backend_intf.cc_facts.source_extension name
      in
      write_file info_path source;
      let copy = Utils.owned_artifact_file ~run_id ~extension:".c" (name ^ suffix) in
      write_file copy source;
      { path = copy; slot = None })
    else
      let prefix = Utils.library_kernel_name (name ^ suffix) ^ "_" in
      let slot =
        own_file owned (fun () ->
            Stdlib.Filename.temp_file prefix Backend_intf.cc_facts.source_extension)
      in
      write_file !slot source;
      { path = !slot; slot = Some slot }
  in
  Utils.protect_cleanup
    ~finally:(fun () -> release_owned owned)
    (fun () ->
      let written =
        match sources with
        | [ source ] -> [ write "" source ]
        | _ -> List.mapi sources ~f:(fun k source -> write (".tu" ^ Int.to_string k) source)
      in
      c_compile_and_load owned ~name:(name ^ part) ~run_id ~retain_debug written)
