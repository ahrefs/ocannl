(** Bindings to the AMD `hiprtc` library.

    HIPRTC is a runtime compilation library for HIP C++, the direct analog of NVIDIA's NVRTC. See:
    {{:https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html} the HIP RTC
     programming guide}. *)

type result
(** See
    {{:https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hiprtc.html} enum hiprtcResult}.
*)

val sexp_of_result : result -> Sexplib0.Sexp.t

exception Hiprtc_error of { status : result; message : string }
(** Error codes returned by hiprtc functions are converted to exceptions. The message stores a
    snake-case variant of the offending hiprtc function name (see {!Hiprtc_ffi.Bindings.Functions}
    for the direct function bindings). *)

exception
  Library_not_found of {
    library : string;
    built_against : string;
    attempts : (string * string) list;
  }
(** hipjit does not link hiprtc: it loads it on the first call that needs it, so an executable
    linking hipjit starts whether or not hiprtc is installed. When it cannot be found, that call
    raises [Library_not_found] (the same exception as {!Hip.Library_not_found}, whose
    documentation gives the search order). On Windows any hiprtc of the same major HIP version is
    accepted ([hiprtc<MM><mm>.dll]), preferring the minor version hipjit was built against. *)

val library_available : unit -> bool
(** Whether hiprtc can be loaded (loading it if not loaded yet). Never raises. *)

val is_success : result -> bool

val error_string : result -> string
(** The name of the error, as reported by [hiprtcGetErrorString]. *)

val version : unit -> int * int
(** The HIP runtime compilation (major, minor) version, from [hiprtcVersion]. *)

type compile_to_code_result = {
  log : string option;
  code : (char Ctypes.ptr[@sexp.opaque]);
  code_length : int;
  included_files : string list option;
      (** See {!included_files}. [None] unless produced by {!compile_to_code_with_includes}. *)
}
(** The values passed from {!compile_to_code} to {!Hip.Module.load_data_ex}. Unlike NVRTC (which
    produces textual PTX assembly), hiprtc produces a binary GPU code object, ready to be loaded as
    a module. *)

val sexp_of_compile_to_code_result : compile_to_code_result -> Sexplib0.Sexp.t

val compile_to_code :
  hip_src:string -> name:string -> options:string list -> with_debug:bool -> compile_to_code_result
(** Performs a cascade of calls: [hiprtcCreateProgram], [hiprtcCompileProgram], [hiprtcGetCode]. If
    you store [hip_src] as a file, pass the file name including the extension as [name]. [options]
    can include for example ["-ffast-math"], ["-g"], or ["--offload-arch=gfx1100"] (see
    {!Hip.Device.attributes.gcn_arch_name}); when no [--offload-arch] is given, hiprtc targets the
    architecture of the current default device. If [with_debug] is [true], the compilation log is
    included even in case of compilation success (see {!compilation_log}).

    NOTE: unlike NVRTC, hiprtc ships built-in headers for the HIP runtime basics, so kernels
    using only those need no include path, and none is prepended to [options]. Other SDK headers
    (e.g. [hip/hip_fp16.h]) are not built in: pass [-I<HIP_PATH>/include] for them, unless the SDK
    is installed under [/usr], whose include directory is on the default search path. *)

val compile_to_code_with_includes :
  hip_src:string -> name:string -> options:string list -> with_debug:bool -> compile_to_code_result
(** Like {!compile_to_code}, but additionally records which header files the compiler actually
    read, see {!included_files}. Implemented by asking the compiler for a make-style dependency
    file (via [-Xclang -dependency-file ... -Xclang -sys-header-deps]) in a temporary file, which
    is parsed and removed. *)

val string_from_code : compile_to_code_result -> string
(** The stored code object binary as a string of bytes (not human-readable, suitable for e.g.
    writing to a [.hsaco] file), see [hiprtcGetCode]. *)

val compilation_log : compile_to_code_result -> string option
(** The stored side output of the compilation, see [hiprtcGetProgramLog]. *)

val included_files : compile_to_code_result -> string list option
(** The header files the compilation actually read, as resolved by the compiler itself (so they
    reflect the [-I] / [-isystem] search order in effect and the files the include directives
    selected, not a guess at them), in first-inclusion order and without duplicates. Useful for
    fingerprinting compilation inputs whose contents can change independently of the hiprtc and
    runtime version numbers (e.g. rocWMMA or HIP SDK headers).

    Excluded: the source itself and hiprtc's built-in headers (e.g. [hiprtc_runtime.h]), which
    comgr materializes as ephemeral copies in a temporary directory; they ship inside the hiprtc /
    hiprtc-builtins / comgr libraries, so their identity is that of the loaded libraries, see
    [Hip.Provenance.loaded_libraries].

    [None] when the result did not come from {!compile_to_code_with_includes}, or when the
    compiler's dependency output does not describe the program: it could not be produced or read
    (e.g. a toolchain that ignores the options), or it does not name the program's own input file.
    The latter is what comgr's compilation cache causes (enabled by default from ROCm 7.2): the
    compiler then sees a preprocessed temporary instead of the source, and a cache hit compiles
    nothing at all. {b Set [AMD_COMGR_CACHE=0] in the environment} (before the process starts, or
    at least before compiling) for the include list to be available there. hipjit does not change
    the process environment itself, since other threads may be reading it inside comgr. [Some []]
    means the compilation read no header files from disk. *)
