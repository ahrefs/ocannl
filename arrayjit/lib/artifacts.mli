open Base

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

val remove_build_files : f:(String.t -> bool) -> unit
(** Removes the files of {!build_files_dir} whose names satisfy the predicate, only while this
    process holds the directory's lock exclusively: when another process holds it, or this one
    cannot take it for any reason, nothing is removed. The lock protects the processes that hold it
    and no others: the files of a process that writes without it, having failed to take it, can go.
    On Windows the files are removed without the lock. *)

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

module For_debug_log : sig
  val artifacts_subdir : unit -> string option
  val log_file_in : scope:string option -> string -> string
end
