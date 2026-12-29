(** Compiles rendered C into a shared library and loads it, and says why where either fails: the
    generated code, the toolchain's configuration, or the host.

    A value {!Cc_backend} re-exports is documented there. *)

type library = {
  lib : Dl.library;
  libname : string;
  bytes : int;
      (** The library file's size as compiled, its weight in the kernel code cache (gh-ocannl-1525).
      *)
}
[@@deriving sexp_of]

val compile_source : name:string -> part:string -> string list -> library
(** [compile_source ~name ~part sources] builds [sources] -- one translation unit, or several linked
    into one library (gh-ocannl-1603) -- under the artifact name [name ^ part], and loads the
    result.

    However it ends, an exception or a [Sys.Break] included, it reaps every compiler process it was
    handed and tries to remove every temporary file it acquired (gh-ocannl-2850). Two things outlive
    it: a compiler whose spawn a [Sys.Break] interrupts before the standard library returns its
    channel ([Unix.open_process_out]), and, on Windows, the library file of a successful load, which
    cannot be deleted while mapped and waits for the unload or for a later process's sweep of stale
    temporaries. A file the debug-file and library-output settings keep in [build_files/] is not a
    temporary.

    A compile, link or load the toolchain rejects is raised as a [Schedule_outcome.Cause_at]. A
    header the compiler could not open is a [Failure] instead, unless the diagnosis of a failed
    compile finds that the configuration rejects even a trivial kernel, as when a flag setting names
    the header. Any other exception propagates as it is, such as the [Sys_error] of a source file
    that cannot be created or written. *)

val translation_units_compiled : unit -> int

val compile_rejection :
  exit_code:int ->
  source_note:string ->
  command:string ->
  compiler_output:string ->
  Ir.Schedule_outcome.cause

type load_refusal = Load_defect | Code_signing_refusal | Library_missing
[@@deriving sexp_of, equal]

val classify_load_refusal : library_present:bool -> string -> load_refusal
val load_refusal_severity : load_refusal -> Ir.Schedule_outcome.severity

type 'lib load_outcome =
  | Loaded of 'lib
  | Loaded_on_retry of { lib : 'lib; first_dlerror : string }
  | Refused of { refusal : load_refusal; dlerror : string; first_dlerror : string option }

val load_retrying_signing_refusal :
  load:(unit -> ('lib, string) Result.t) ->
  pause:(unit -> unit) ->
  library_present:(unit -> bool) ->
  'lib load_outcome
