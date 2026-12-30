(** Loading the HIP runtime and hiprtc shared libraries at first use.

    hipjit does not link [amdhip64] or [hiprtc]: an executable that links hipjit starts whether or
    not they can be found, and a missing library shows up as {!Library_not_found} from the first
    call that needs it. This matters to programs that link hipjit only to offer an optional HIP
    backend.

    The libraries are looked for in:
    - on Windows, for the HIP runtime only: the system's default DLL search first ([System32],
      where the AMD display driver installs the runtime it supports, then [PATH]);
    - the SDK named by the [HIP_PATH] environment variable at run time ([lib] / [lib64]; [bin] on
      Windows);
    - the SDK hipjit was built against ({!build_hip_path});
    - on Windows, every [%ProgramFiles%\AMD\ROCm\<version>\bin], newest first;
    - the system's default search: [LD_LIBRARY_PATH] and the loader cache on Linux, [PATH] on
      Windows.

    Only libraries of the major HIP version hipjit was built against are accepted: its types and
    structure layouts come from that version's headers. On Windows hiprtc's file name also carries
    the minor version ([hiprtc0701.dll]); there any minor version of the same major is accepted,
    preferring the one hipjit was built against, then the newest, so that an SDK update does not
    break an installed hipjit.

    With glibc the libraries load while the C [stdout] and [stderr] are glibc's own streams, as
    when they were linked: the HIP runtime copies [stderr] as it loads, and at exit closes that
    copy if [stderr] has changed since, which would free a stream the program had installed in
    [stderr] before its first HIP call. *)

val build_hip_path : string
(** The SDK prefix hipjit was built against: the [HIP_PATH] that the [conf-hip] opam package
    exported at build time (on Windows, a junction that [conf-hip-config] re-points when the SDK
    it resolves changes). *)

exception
  Library_not_found of {
    library : string;  (** E.g. ["the HIP runtime (amdhip64)"]. *)
    built_against : string;  (** The HIP version hipjit was built against, e.g. ["7.1"]. *)
    attempts : (string * string) list;
        (** Each location tried, with why it did not work; in search order. *)
  }
(** Raised by the first call into a library that cannot be loaded. Not cached: the next call
    searches again. Has a registered printer. *)

type spec = {
  library : string;  (** A description for messages, e.g. ["the HIP runtime (amdhip64)"]. *)
  version : int * int;  (** The HIP version (major, minor) hipjit was built against. *)
  file : string;  (** The file name of the library for that version, e.g. ["libhiprtc.so.7"]. *)
  compatible : string -> int option;
      (** For another file name (lowercased) in an SDK directory, [Some rank] when it can stand in
          for [file]: a higher rank is tried first. *)
  symbol : string -> string;
      (** The exported symbol for an API function name: HIP's headers rename some functions with
          macros (from HIP 6, [hipGetDeviceProperties] is [hipGetDevicePropertiesR0600]). *)
  system_first : bool;  (** Try the system's default search before the SDK directories. *)
  preload : string -> bool;
      (** Files (lowercased names) next to the library to also load, after loading the library
          from an SDK directory: the Windows HIP stack loads comgr at run time by bare file name,
          which finds an already-loaded module of that name but does not search the SDK's
          directory. Load failures are ignored. *)
}

type t

val make : spec -> t
(** Nothing is loaded until the first {!handle}. *)

val handle : t -> nativeint
(** Loads the library on first use. Thread- and domain-safe.
    @raise Library_not_found *)

val available : t -> bool
(** Whether the library is or can be loaded (loading it if needed). Never raises. *)

val loaded_from : t -> string option
(** The file the library was loaded from (a bare file name when the system's search found it),
    once loaded. *)

val missing_symbols : t -> string list -> string list
(** [missing_symbols t names]: the API function names among [names] whose exported symbol
    ([spec.symbol name]) the library does not export, in the order given. Loads the library but
    calls nothing in it: for checking every binding without a device.
    @raise Library_not_found *)

val symbol_address : t -> string -> nativeint
(** The address of the exported symbol of an API function, for a C stub that calls it. Loads the
    library on first use. A missing symbol raises [Failure].
    @raise Library_not_found *)

(** Bindings whose foreign functions resolve their symbol, loading the library if need be, at
    their first call. A missing symbol raises [Failure] at that call. *)
module Foreign (_ : sig
  val library : t
end) :
  Ctypes.FOREIGN
    with type 'a fn = 'a Ctypes.fn
     and type 'a return = 'a
     and type 'a result = 'a
