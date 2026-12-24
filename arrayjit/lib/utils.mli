(** Shared utilities of arrayjit: the global settings and configuration reading (command line,
    environment, config file, profiles) with its key registry and cache-identity classification,
    debug-artifact and log paths with their startup cleanup, routine-log capture, C-stderr and
    device-init safeguards, and small list, sexp and float-rendering helpers. *)

open Base

val count_backend_compile : unit -> unit
(** Counts one completed backend compile (code generation or deferred device compile) on this
    domain. *)

val backend_compiles : unit -> int
(** The number of backend compiles completed on this domain so far; see {!count_backend_compile}. *)

include module type of Config with module For_debug := Config.For_debug

val os_process_id : unit -> int
(** The operating system's id of this process (unlike [Unix.getpid] on Windows):
    {!Atomic_file.os_process_id}. *)

(** The advisory lock that keeps a sibling's artifact cleanup off this process's artifacts. *)
module Artifacts_lock : sig
  val path : string -> string
end

val build_files_dir : unit -> String.t
(** The debug-artifact directory [build_files/<prefix>/], created if missing. The first call in this
    process (of this, {!build_file} or any writer built on it) empties the directory first when
    [clean_up_build_files_on_startup] is set; no later call does. *)

val build_file : String.t -> String.t
(** The path of an artifact in {!build_files_dir}, prepared for a write as that is; shields this
    process's artifacts from cleanups. Routine artifacts go through {!routine_artifact_path} rather
    than calling this directly. *)

val dynamic_library_extension : string
(** The file extension of a dynamically loaded library on this platform. *)

external lock_holder_pid : Unix.file_descr -> int = "ocannl_lock_holder_pid"
(** The OS id of a process blocking an exclusive lock on the file: [0] if none, [-1] if unknown. *)

external process_alive : int -> bool = "ocannl_process_alive"
(** Whether a process with this OS id is running; one that cannot be queried counts as running. *)

val process_nonce : unit -> string
(** A random token drawn once per process, telling apart processes that report the same OS id. *)

val library_kernel_name_limit : int
(** The most bytes of a kernel name that an owner-recording artifact's file name carries. *)

val library_kernel_name : String.t -> String.t
(** The cleaned kernel name, cut at a UTF-8 boundary with a digest suffix if over the limit. *)

val routine_artifact_stem : string -> string
(** The stem used for a routine's shared build artifacts. Long names and names containing the
    reserved digest separator [~] carry a bounded readable prefix and a digest of the full name.
    Routine artifacts under [build_files/<exe>/] should use {!routine_artifact_name} or
    {!routine_artifact_path} rather than assembling suffixes and extensions by hand. *)

val routine_artifact_name : ?suffix:String.t -> extension:String.t -> String.t -> String.t
(** [routine_artifact_name ?suffix ~extension name] is the cleaned basename of routine [name]'s
    shared artifact in {!build_files_dir}: {!routine_artifact_stem}[ name] followed by [suffix]
    (default [""]) and [extension]. Taking routine name, suffix (such as [".part0"], [".tu0"],
    ["-unoptimized"], ["-debug"]) and extension (such as [".c"], [".cu"], [".ptx"], [".ll"])
    separately keeps every writer and reader on the same stem mapping. *)

val routine_artifact_path : ?suffix:String.t -> extension:String.t -> String.t -> String.t
(** [routine_artifact_path ?suffix ~extension name] is {!build_file} of
    {!routine_artifact_name}[ ?suffix ~extension name]. All writers and readers of routine artifacts
    under [build_files/<exe>/] go through this constructor (directly, or via
    {!output_to_build_file}, {!open_build_file}, or [Test_utils.Generated]); a program that only
    names an artifact for another uses {!routine_artifact_lookup}. *)

val routine_artifact_lookup : ?suffix:String.t -> extension:String.t -> String.t -> String.t
(** The same path as {!routine_artifact_path}, computed only: it creates, locks and deletes nothing,
    so a read-only lookup -- [tools/routine_artifact.exe], {!maybe_print_routine_artifact} -- leaves
    both artifact trees as it found them. *)

val log_file_lookup : String.t -> String.t
(** The same path as {!diagn_log_file}, computed only, as {!routine_artifact_lookup}'s is. *)

val maybe_print_routine_artifact : unit -> unit
(** If [--print-routine-artifact] is present on [Sys.argv], prints
    {!routine_artifact_lookup}[ ?suffix ~extension routine] parsed from [--routine <name>], optional
    [--suffix <s>], and [--ext <ext>] and exits [0]. Nothing in either artifact tree is created or
    removed: their cleanup runs at a process's first write, not while [Utils] initializes. *)

val kept_library_name : pid:int -> nonce:string -> run_id:int -> String.t -> string
(** The owner- and run-recording file name of a library kept in the build directory. *)

type kept_library = {
  kernel_name : string;
  owner_pid : int;
  owner_nonce : string;
  library_run_id : int;
}
(** The owner and the compile a library's file name records. *)

val temp_library_marker : string
(** The prefix every OCANNL temporary library's file name opens with. *)

val temp_library_prefix : pid:int -> nonce:string -> run_id:int -> String.t -> string
(** The owner- and run-recording [Filename.temp_file] prefix of a temporary library. *)

val temp_library_sweep_min_age : float
(** Seconds since its last write before a sweep removes a gone owner's temporary library. *)

val parse_kept_library_name : String.t -> kept_library option
(** Inverts {!kept_library_name}; [None] for any other file name. *)

val parse_temp_library_name : String.t -> kept_library option
(** The owner and compile of a {!temp_library_prefix}-named library; [None] for any other name. *)

val owned_artifact_file : run_id:int -> extension:string -> String.t -> String.t
(** Where this process keeps an artifact of a kernel's compile [run_id], under an owner-recording
    name. *)

val kept_library_file : run_id:int -> String.t -> String.t
(** Where this process keeps the library of a kernel's compile [run_id]. *)

val temp_library_file : run_id:int -> String.t -> String.t
(** Allocates a temporary library path in the system temp directory for a kernel's compile [run_id],
    under an owner-recording {!temp_library_prefix} and {!dynamic_library_extension}. The first call
    in a process sweeps aged temporary libraries of departed owners once before allocating the path
    (gh-ocannl-1268, gh-ocannl-2710). *)

val log_files_dir : unit -> String.t
(** The log directory [log_files/<prefix>/], created if missing, prefixed as {!build_files_dir}; its
    first call empties it first when [clean_up_log_files_on_startup] is set, as there. *)

val diagn_log_file : String.t -> String.t
(** The path of a log in {!log_files_dir}, prepared for a write as that is; shields this process's
    logs from sibling cleanups. *)

val require_artifact_dir : String.t -> unit
(** [require_artifact_dir file] raises [Sys_error] naming the directory of the artifact [file] when
    that directory does not exist. {!build_files_dir} and {!log_files_dir} create theirs best
    effort, since many callers only need a path; a writer that cannot report a failed open itself --
    a cc kernel's C-side [fopen] of its log -- calls this first. *)

val get_local_debug_runtime : unit -> (module Minidebug_runtime.Debug_runtime)
(** The ppx_minidebug runtime, configured from the debug-logging settings. *)

val set_log_level : int -> unit
(** Sets [settings.log_level] and the debug runtime's log level. *)

val routine_log_level_notice : string
(** The one-time stderr notice when settings restore finds routine logging requested at a log level
    too low to enable it. *)

val restore_settings : unit -> unit
(** Reapplies the startup log level and rereads the other {!val-settings} inputs from the command
    line, environment, config file and profiles. These keys cannot carry in-process statements
    because {!state_config} refuses them. *)

val with_runtime_debug : unit -> bool
(** Whether compilation keeps debug information: debug files on and [log_level > 1]. *)

val debug_log_from_routines : unit -> bool
(** Whether kernels log their execution: [debug_log_from_routines] on and [log_level > 1]. *)

(** {2 The forced [Tile_mma] decline (gh-ocannl-1308)}

    A test-only hook: with [OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE=1] every [Tile_mma] the C
    renderers meet declines to the lane-0 scalar fallback, so a routine that would have tensorized
    carries a [Scalar_fallback] census ([C_syntax.mma_summary]) while computing the same values.
    That is the negative control of every census claim (a claim that a tensorized routine DID
    tensorize), made a reproducible leg instead of a hand patch: under the hook a census claim must
    fail and the parity claims beside it must hold.

    It is not a configuration key, because no user should ever set it: it is in the reserved
    [OCANNL_TOOL_...] namespace, and the stanzas that run under it declare
    [(env_var OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE)] so that setting it reruns them
    ([test/operations/env_var_deps] holds this read to its exemption). The decline is taken at the
    fragment scope as well as per statement ([C_syntax]'s [render_mma_fragment_scope]): forcing only
    the statement inside a scope the backend hook already rendered would emit scalar code over an
    intrinsic fragment that has no local array, which does not compile on Metal. The schedule cache
    keys the hook ([Schedule_cache.codegen_tag]), so a forced routine is never served from, nor
    stored as, an entry of the normal regime.

    Read from the environment once, at startup; {!force_tile_mma_decline} overrides it in-process,
    for a test that compares both regimes in one run. *)

val force_tile_mma_decline : bool option ref
(** [Some b] overrides [OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE]; [None] (the default) defers to it.
    Set it before compiling, from the domain that compiles. *)

val tile_mma_decline_forced : unit -> bool
(** Whether every [Tile_mma] declines: {!force_tile_mma_decline}, else the variable. A value of the
    variable other than [1], [0] or empty raises [Invalid_argument] here, at its first use. *)

external detach_c_stderr : unit -> bool = "ocannl_detach_c_stderr"
(** Points C [stderr] at its own dup of the real stderr; the stub behind {!c_stderr_detached},
    unused in-tree, so a caller that took over fd 2 can redo the detachment. *)

val c_stderr_detached : bool
(** Whether C [stderr] was detached at startup, so foreign C chatter skips a later fd 2 redirect. *)

external c_stderr_replaceable : unit -> bool = "ocannl_c_stderr_replaceable"
(** Whether this C runtime's [stderr] can be replaced at all (glibc, Darwin). *)

val host_is_darwin : bool
(** Whether the host is macOS (Darwin), as this library's build target says (gh-ocannl-1741): the
    one predicate behind the cc backend's kernel link flags and the tests gating on Darwin, read
    without shelling out to [uname]. *)

val host_is_darwin_arm64 : bool
(** Whether the host is arm64 macOS, which refuses to map unsigned code (gh-ocannl-1741). *)

external collapse_c_stderr_noise : unit -> bool = "ocannl_collapse_c_stderr_noise"
(** Collapses ROCm's per-event C [stderr] lines into a count; the stub behind
    {!c_stderr_noise_collapsed}, unused in-tree. *)

val c_stderr_noise_collapsed : bool lazy_t
(** Whether ROCm's per-event C [stderr] chatter is collapsed, installing the filter when forced. *)

(** What {!bounded_exit_teardown} did with one resource. *)
type exit_teardown_outcome =
  | Torn_down
  | Disabled  (** [exit_stream_teardown_timeout] is [0] or negative. *)
  | Still_busy  (** Not idle within the bound: left to the driver, never waited on further. *)
  | Failed of exn  (** [is_idle] or [teardown] raised; the exception is swallowed. *)

val default_exit_stream_teardown_timeout : float
(** The [exit_stream_teardown_timeout] used when the setting is absent or not a finite number. *)

val default_device_init_deadline : float
(** The [device_init_deadline], in seconds, used when the setting is absent or not a finite number.
*)

type exit_teardown_resource = { what : string; is_idle : unit -> bool; teardown : unit -> unit }
(** One resource for {!bounded_exit_teardown}; [what] names it in diagnostics. *)

val bounded_exit_teardown : exit_teardown_resource list -> exit_teardown_outcome list
(** Tears down each resource once idle, all under one exit timeout; never raises. *)

val exit_teardown_observer : (what:string -> exit_teardown_outcome -> unit) option ref
(** Test-only: when set, {!bounded_exit_teardown} tells it each resource's outcome, in order, once
    all are settled. Nothing registered after a backend's exit teardown can run after it, so this is
    how a test sees what that teardown did (gh-ocannl-1048). *)

external device_init_deadline_supported : unit -> bool = "ocannl_device_init_deadline_supported"
(** Whether this build can arm the device-init deadline at all (not on Windows). *)

val device_init_deadline_tag : string
(** The fixed start of the diagnostic the device-init deadline writes. *)

val device_init_test_stall : (unit -> unit) option ref
(** Test-only: run inside {!with_device_init_deadline}'s guarded region, before the guarded call. *)

val driver_init_test_stall : (unit -> unit) option ref
(** Test-only: run right before a GPU backend's one-time driver initialization call. *)

val poll_within : seconds:float -> (unit -> bool) -> bool
(** [poll_within ~seconds ready] returns [true] as soon as [ready] succeeds. Once [seconds] of host
    wall time have elapsed, it asks once more before returning [false].

    CUDA and HIP include this wait in autotuning measurements. We spin for the first 100 ms because
    sleeping after 64 spins shifted the isolated 512×512 matmul median outside the controls'
    interquartile range on CUDA and discrete HIP (gh-ocannl-2960). Thereafter we request 1 ms sleeps
    between polls. The OS can delay wake-up further, so the final poll can fall past the bound. *)

val with_device_init_deadline : backend_name:string -> (unit -> 'a) -> 'a
(** Runs a device init or query under [device_init_deadline] seconds, dying by SIGALRM past it. *)

val get_global_run_id : unit -> Int.t
(** A fresh run id per call, unique across the process's backends. *)

val union_find :
  equal:('a -> 'a -> bool) -> ('a, 'a, 'b) Map.t -> key:'a -> rank:Int.t -> 'a * Int.t
(** The root of [key] in a parent-pointer map, with [rank] plus the number of steps taken. *)

val union_add : equal:('a -> 'a -> bool) -> ('a, 'a, 'b) Map.t -> 'a -> 'a -> ('a, 'a, 'b) Map.t
(** Merges the classes of two elements in a parent-pointer map. *)

val unique_keep_first : equal:('a -> 'a -> bool) -> 'a list -> 'a List.t
(** Filters the list keeping the first occurrence of each element. *)

val sorted_diff : compare:('a -> 'b -> int) -> 'a List.t -> 'b list -> 'a List.t
(** The multiset difference of two lists sorted in increasing order. *)

val remove_elem : equal:('a -> 'b -> bool) -> 'a -> 'b list -> 'b List.t
(** Removes the first element of the list equal to the given one. *)

type atomic_bool = bool Atomic.t
(** An atomic boolean. *)

val sexp_of_atomic_bool : bool Atomic.t -> Sexp.t
(** The current value as a sexp. *)

type atomic_int = int Atomic.t
(** An atomic integer. *)

val sexp_of_atomic_int : int Atomic.t -> Sexp.t
(** The current value as a sexp. *)

val sexp_append : elem:Sexp.t -> Sexp.t -> Sexp.t
(** Prepends [elem] to a sexp list, or pairs it with an atom. *)

val sexp_mem : elem:Sexp.t -> Sexp.t -> bool
(** Whether [elem] equals the atom, or is a member of the list. *)

val normalize_exponent : String.t -> String.t
(** Strips leading zeros from a float rendering's exponent, so it does not depend on the C runtime.
*)

val decimal_float_literal : Float.t -> String.t
(** A decimal floating literal that parses back to exactly the double; non-finite ones as words. *)

(** [Base.Lazy] plus ppx_minidebug's sexp converters. *)
module Lazy : sig
  include module type of struct
    include Base.Lazy
  end

  val sexp_of_t : ('a -> Sexp.t) -> 'a t -> Sexp.t
  val sexp_of_lazy_t : ('a -> Sexp.t) -> 'a t -> Sexp.t
end

(** Whether something is skipped, required, or optional with a callback for when it is missing. *)
type requirement =
  | Skip
  | Required
  | Optional of { callback_if_missing : unit -> unit [@sexp.opaque] }
[@@deriving sexp_of]

val output_to_build_file :
  ?suffix:String.t -> extension:String.t -> String.t -> (PPrint.ToChannel.document -> unit) option
(** When debug files are on, truncates {!routine_artifact_path}[ ?suffix ~extension name] and
    returns a printer appending to it. *)

exception User_error of string
(** An error the user's program or configuration caused, rather than a bug. *)

type build_file_channel = { f_path : string; oc : Stdlib.out_channel; finalize : unit -> unit }
(** An open file for generated code: its path, its channel, and the flush-and-close. *)

val open_build_file : ?suffix:String.t -> extension:String.t -> String.t -> build_file_channel
(** Opens {!routine_artifact_path}[ ?suffix ~extension name] when debug files are on, else a temp
    file with a bounded prefix and [extension]. *)

val captured_log_prefix : string ref
(** The prefix marking a routine log line on stdout for {!capture_stdout_logs} to collect; never
    empty, which {!capture_stdout_logs} refuses. *)

type captured_log_processor = { log_processor_prefix : string; process_logs : string list -> unit }
(** A handler of the captured log lines carrying its prefix. *)

val add_log_processor : prefix:string -> (string list -> unit) -> unit
(** Registers a handler of the captured lines carrying [prefix] (prefix removed) with the innermost
    open {!capture_stdout_logs} window of the calling domain; with none live, the registration is
    dropped, and beside another domain's live window it raises [Failure]. *)

external flush_c_streams : unit -> unit = "ocannl_flush_c_streams"
(** Flushes the C runtime's stdio streams. *)

val capture_stdout_logs : (unit -> 'a) -> 'a
(** Runs [f], handing the log lines printed while it runs to the processors registered with this
    window, then restoring the enclosing window. A nested window hands its lines on to the enclosing
    window too, in their place in stdout order. Program output passes through byte for byte. One
    window is live per process at a time, and it belongs to the domain that opened it: another
    domain opening a window, registering a log processor or making a logged launch beside it raises
    [Failure] naming both domains. *)

val routine_log_window : drain:(unit -> unit) -> (unit -> unit) -> unit
(** Runs a logged GPU [launch] (then [drain]) in a capture window when stream-file logs need one. *)

val routine_logs_dropped_notice : string
(** What {!log_debug_routine_logs} prints on stderr, once per process, when it drops lines. *)

val log_debug_routine_logs : log_contents:string List.t -> stream_name:String.t -> unit
(** Appends routine log lines to the stream's log file, or to the debug trace when that is off. A
    build without [OCANNL_LOG_LEVEL_UTILS] compiles that trace out: the lines are then dropped, and
    the first such call that had lines prints {!routine_logs_dropped_notice}. *)

val log_debug_routine_file : log_file_name:string -> stream_name:String.t -> unit
(** {!log_debug_routine_logs} of a file's lines, then removes the file. *)

val gcd : Int.t -> Int.t -> Int.t
(** The greatest common divisor of the absolute values. *)

val macos_platform_uuid : String.t -> string option
(** The digest of a well-formed, nonzero [IOPlatformUUID] found in [ioreg] output. *)

val macos_timing_environment : unit -> (string * String.t option) Option.t
(** On macOS, the host's hashed platform UUID and, if available, the OS build version. Queried once
    per process; several domains may ask at once (gh-ocannl-2791). *)

val capability_file : string -> string option
(** The first line of a host capability file, trimmed. Absent when unreadable or blank. *)

val included_headers : String.t -> String.t List.t
(** The headers a C or C++ text includes by [#include <...>], in order. *)

val capability_dir : requires:string List.t -> String.t option -> String.t
(** A found directory as a capability record: resolved path, plus missing headers or their digest.
*)

val files_content_digest : string list -> string option
(** One digest of the named files' paths and contents, in the given order (gh-ocannl-1026): unlike a
    size-and-mtime stamp, it moves when a file is replaced by one of equal length under a restored
    timestamp, as a package manager installs. [None] when any file is unreadable. *)

val finish_cleanup : (unit -> unit) -> unit
(** [finish_cleanup f] runs an idempotent cleanup [f ()], holding any exception arriving mid-cleanup
    (such as [Sys.Break] at an allocation inside [f]) while [f] runs again to completion, then
    re-raising it (gh-ocannl-2850). *)

val protect_cleanup : finally:(unit -> unit) -> (unit -> 'a) -> 'a
(** [protect_cleanup ~finally f] runs [f ()] and then {!finish_cleanup}[ finally] on both normal
    return and exception, allocating nothing between [f] exiting and [finally] starting (unlike
    [Base.Exn.protect] and [Stdlib.Fun.protect], which capture a backtrace before calling
    [~finally], so a [Sys.Break] there skips the cleanup). [finally] must be idempotent. *)

val with_acquired : acquire:(unit -> 'r) -> release:('r -> unit) -> ('r -> 'a) -> 'a
(** [with_acquired ~acquire ~release f] acquires a resource with [acquire ()] and hands it to [f],
    running [release resource] on return or exception with no allocation between [acquire ()]
    returning and [f] starting, nor between [f] exiting and [release] starting (gh-ocannl-2850). *)

(** Re-exports the shared datatypes: [Set_O], [safe_lazy], [Tree_map], map-ref helpers, ... *)
include module type of struct
  include Datatypes
end

module Cpu_topology = Cpu_topology
(** CPU topology facts for the worker-pool uniformity policy. *)

module Atomic_file = Atomic_file
(** Publishing a file so that no reader ever observes a half-written one. *)

module Host_load = Host_load
(** Host CPU accounting, telling a co-tenant apart from a routine's own variance. *)
