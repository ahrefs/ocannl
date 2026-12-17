module Impl : sig
  include Ir.Backend_impl.Lowered_backend

  val hip_to_code : name:string -> string -> Hiprtc.compile_to_code_result
  (** Compile one complete HIP source through the same option assembly as backend-generated kernels.
      Exposed for hardware-backed compiler regression probes; callers normally enter through
      {!compile}. *)

  val routine_name_probe : with_rocwmma:bool -> unit -> Ir.C_syntax.routine_name_probe
  (** The kernel prelude and compiler used by the routine-name harvest (gh-ocannl-1338). The
      ordinary HIP prelude is always present. [with_rocwmma] selects the tensorized context. *)

  val init_for_inline_tests : unit -> unit
  (** Runs one-time HIP driver initialization while absorbing non-process-fatal driver failures, the
      exact handler the inline-test startup hook executes (gh-ocannl-2850). Exposed for tests. *)

  val allocate_mapped_phase_memory_for_test : int -> unit -> unit
  (** Allocates a mapped host phase buffer of the given workgroup count and returns its release
      callback, exercising the [Mapped_phase_memory.allocate] cleanup handler (gh-ocannl-2850).
      Exposed for tests. *)
end

val hip_include_options : unit -> string list
(** The [-I] options a hiprtc compile needs in order to find the HIP headers ([<hip/hip_fp16.h>],
    [<hip/hip_fp8.h>]): the no-spaces junction conf-hip-config creates on Windows, HIP_PATH, then
    /opt/rocm and the distro tree /usr as the fallbacks; empty on a Linux box where hiprtc's
    built-in headers suffice. Separated out of the compile path so that other hiprtc callers agree
    with it rather than reimplementing a subset — tools/fp8_soak.ml's HIP arm is one, and the CUDA
    half of that program learned in review what a divergent guess costs (a soak that probes "ready"
    and then fails to compile wherever the SDK is not where the guess looked). *)

val hip_path_shadowed_tag : string
(** The prefix of the one-time stderr warning {!warn_if_hip_path_shadowed} prints. *)

val hip_path_warning_once :
  checked:bool Stdlib.Atomic.t ->
  hip_path:string option ->
  rocm_path:string option ->
  default_root:string option ->
  string option
(** The warning text when [hip_path] is set and non-empty, [rocm_path] unset or empty, and
    [hip_path] is not [default_root] (the SDK root the backend resolves with [HIP_PATH] unset;
    [None] when there is none) -- at the first such call for a given [checked] flag only, which the
    warning itself sets. comgr puts its own ROCm root's include directory ahead of [HIP_PATH]'s,
    whatever [-I] names either, so the root's headers may win (gh-ocannl-2806); the text makes no
    claim about which tree did. Callers pass [hip_path] and [default_root] as realpaths. *)

val warn_if_hip_path_shadowed : unit -> unit
(** {!hip_path_warning_once} on the process environment and a process-wide flag, printed on stderr.
    The backend calls it before each hiprtc compile, so the first compile whose environment
    qualifies warns. *)

val resolve_rocwmma_include_dir :
  ?realpath:(string -> string) ->
  ?hip_sdk_include_dir:string option ->
  ?latched_rocm_path:string option ->
  ?latched_hip_path:string option ->
  rocwmma_path:string option ->
  localappdata:string option ->
  rocm_path:string option ->
  hip_path:string option ->
  file_exists:(string -> bool) ->
  unit ->
  string option
(** Pure resolution of the rocWMMA include directory under hiprtc/comgr's search order
    (gh-ocannl-2866). Covers what the backend itself controls: [ROCWMMA_PATH], the directory under
    [LOCALAPPDATA], [ROCM_PATH], [HIP_PATH], comgr's default roots (the explicit [ROCM_PATH] when
    non-empty, else the default roots present on disk, including headerless runtime-only roots), the
    cached [hip_sdk_include_dir], and the [(ROCM_PATH, HIP_PATH)] values recorded before the first
    hiprtc compile ([latched_rocm_path], [latched_hip_path]). Returns [Some dir] only when every
    possible winner is the same tree and that tree is complete ([rocwmma/internal/types.hpp]
    present).

    Boundary: deliberately does NOT read or model flags in [hip_extra_compile_options] (and never
    reorders them). [hip_extra_compile_options] is a diagnostic raw-flag setting; a caller who adds
    an include path there, in any spelling, owns which rocWMMA tree wins, while [ROCWMMA_PATH] is
    the supported way to select one. [file_exists] is queried on default root directories as well as
    header paths, matching [Stdlib.Sys.file_exists]; [realpath] defaults to identity for
    filesystem-free tests, while the live probe passes [Unix.realpath] so symlinks and junctions
    compare by target while preserving the chosen spelling. *)

val hip_probe_include_options : unit -> string list
(** The HIP and rocWMMA include options used for the routine-name probe's full prelude. The harvest
    uses the same search order to resolve the installed SDK sources. *)

val fp8_guard_source : unit -> string
(** The device-side source text of the two guarded narrowing helpers HIP emits in place of a bare
    float-to-e5m2 cast (gh-ocannl-647): [ocannl_single_to_fp8_uniform] and
    [ocannl_double_to_fp8_uniform], concatenated, exactly as {!Builtins_hip} hands them to a kernel.

    Exposed so that a program verifying the guard sweeps the SHIPPED definitions rather than a
    transcription of them — the same discipline as the host side of tools/fp8_soak.ml, which reaches
    [builtins.c]'s codec by [extern] instead of restating it. Raises [Utils.User_error] if either
    helper is renamed out from under it, so the verification cannot quietly become vacuous. *)

val host_capabilities : unit -> (string * string) list
(** What this backend probes on the host without opening a device (gh-ocannl-1038): the HIP SDK
    include tree ([hip_include]), the complete rocWMMA header tree tile-MMA support requires
    ([rocwmma_include]) -- each in [Utils.capability_dir]'s form, so a tree repointed, appearing, or
    upgraded in place moves it -- the hiprtc library's version, and the loaded amdgpu module's
    version and source checksum wherever sysfs exposes them. {!Context.host_capabilities} collects
    it. *)
