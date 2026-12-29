(** Shared CUDA/HIP syntax configuration, dialect descriptors, and host-side math/cache helpers.

    Keeping the dialect descriptors ({!Cuda}, {!Hip}) and shared scalar syntax functor ({!Make}) in
    [arrayjit.ir] lets host tests exercise CUDA and HIP syntax rendering, identifier hygiene, header
    discovery, and schedule-cache tags without linking the optional [cudajit] or [hipjit] libraries.
*)

val cuda_fast_math : unit -> bool
(** CUDA's math policy (gh-ocannl-1710): whether nvrtc compiles with [--use_fast_math]
    ({!Compiler_options.nvrtc_math_options}) and f32 [Tanh_approx] renders the [__tanhf] intrinsic.
    On by default; [profile=reproducible] turns it off. The one reader of the key, so the compile,
    the rendering, and the CUDA schedule-cache regime cannot disagree. *)

val hip_fast_math : unit -> bool
(** HIP's math policy (gh-ocannl-1779): whether hiprtc compiles with [-ffast-math]
    ({!Compiler_options.hip_math_options}). On by default; [profile=reproducible] turns it off. The
    one reader of the key, so the compile and the HIP schedule-cache regime cannot disagree. Unlike
    CUDA's, it changes no rendering: [Builtins_hip]'s wrappers are IEEE under either state. *)

val hip_extra_compile_options : unit -> string list
(** Diagnostic extra hiprtc compiler options (gh-ocannl-2344): whitespace-separated flags appended
    at the end of every hiprtc compile. Empty by default. The one reader of the key, so the compile,
    {!Hip.compiler_contraction_off}, and the HIP schedule-cache regime cannot disagree. *)

val graph_capture_enabled : unit -> bool
(** Whether a multi-segment routine's launches may be captured into a driver graph: the
    [gpu_graph_capture] setting is on and routines are not logging (the log id is a fresh kernel
    argument every run). The one reader of the key, asked by both backends' [sequence_segments] and
    both {!Cuda.codegen_tag} and {!Hip.codegen_tag}, so a crown is never keyed under a dispatch
    regime it was not timed in. Recomputed per call: both settings are mutable within a process. *)

(** Shared dialect contract supplied by {!Cuda} and {!Hip} and consumed by {!Make}.

    Separates the per-dialect scalar and metadata knobs that {!Make} parameterizes over from the
    backend-specific header helpers and schedule-cache tag builders on {!Cuda} and {!Hip}. Builtin
    tables live in the standalone [builtins_cuda] and [builtins_hip] libraries outside
    [arrayjit.ir], so each {!Make} application supplies [builtins] alongside [include Cuda] or
    [include Hip]. *)
module type DIALECT = sig
  val name : string
  (** Backend display name (["CUDA"] or ["HIP"]), passed to shared syntax helpers. *)

  val backend_facts : Backend_intf.backend_facts
  (** Static capability facts for this dialect (identifier prefix, select-blend policy, barrier loop
      unroll control). *)

  val error_prefix : string
  (** Prefix used in [invalid_arg] messages for unsupported operator/precision combinations. *)

  val bf16_typ : string
  (** Dialect type name for bfloat16 ([__nv_bfloat16] or [__hip_bfloat16]). *)

  val fp8_typ : string
  (** Dialect type name for fp8 e5m2 ([__nv_fp8_e5m2] or [__hip_fp8_e5m2]). *)

  val bf16_arithmetic_intrinsics : bool
  (** Whether bfloat16 [+], [-], [*], [/] render as [__hadd]/[__hsub]/[__hmul]/[__hdiv] rather than
      plain C infix operators. *)

  val bf16_relu : string * string
  (** Prefix and suffix wrapping a bfloat16 operand for [Relu]. *)

  val tanh_approx : unit -> string
  (** f32 [Tanh_approx] function name under the current math policy. *)

  val compiler_contraction_off : unit -> bool
  (** Whether the compile's option vector pins floating-point contraction off
      ({!C_syntax.C_syntax_config.compiler_contraction_off}, gh-ocannl-1457). *)

  val precise_half_functions : unit -> bool
  (** Whether half unary math functions ([Exp] .. [Tanh_approx]) render as the f32 rendering of the
      widened operand narrowed once, rather than as the vendor's half intrinsics. *)

  val sin_f32 : string
  (** f32 (and widened bfloat16) [Sin] function name. *)

  val cos_f32 : string
  (** f32 (and widened bfloat16) [Cos] function name. *)

  val sqrt_f32 : string
  (** f32 (and widened bfloat16) [Sqrt] function name, also used under [Recip_sqrt]. *)

  val fmod_f32 : string
  (** f32 (and widened bfloat16/half) [Mod] function name. *)

  val fmod_f64 : string
  (** f64 [Mod] function name. *)

  val recip_sqrt_f64 : string * string
  (** Prefix and suffix wrapping an f64 operand for [Recip_sqrt]. *)

  val div_f64 : string option
  (** Optional helper function name for f64 [Div] (and [Recip] as [1.0 / x]) where plain [/] is not
      IEEE. *)

  val fp8_from_float_syntax : string * string
  (** Prefix and suffix narrowing a [float] expression to {!fp8_typ}. *)

  val vendor_routine_idents : string list
  (** Identifiers rejected as kernel names after the dialect's vendor prelude
      ({!C_syntax.C_syntax_config.vendor_routine_idents}). *)

  val workgroup_start_alignment : int
  (** Alignment in bytes that the dialect's compiler may impose between shared-memory arrays
      ({!C_syntax.C_syntax_config.workgroup_start_alignment}). *)

  val workgroup_reporting_granule : int
  (** Granule in bytes of the runtime's reported static shared-memory size
      ({!C_syntax.C_syntax_config.workgroup_reporting_granule}). *)

  val convert_precision :
    typ_of_prec:(Ops.prec -> string) -> from:Ops.prec -> to_:Ops.prec -> string * string
  (** Prefix and suffix converting a scalar expression from precision [from] to [to_], given the
      dialect's {!C_syntax.C_syntax_config.typ_of_prec}. *)
end

(** CUDA dialect descriptor, toolkit headers, and schedule-cache codegen tag. *)
module Cuda : sig
  include DIALECT

  val header_prelude : string
  (** Unconditional CUDA kernel prelude (half, bfloat16, fp8 headers and math constants). *)

  val conditional_includes : (string * string) list
  (** Marker-to-directive pairs prepended only when a kernel mentions the marker (e.g.
      [nvcuda::wmma] -> [#include <mma.h>]). *)

  val prelude_headers : unit -> string list
  (** Header paths named by {!header_prelude}, for host capability fingerprinting. *)

  val conditional_headers : unit -> string list
  (** Header paths named by {!conditional_includes}, for host capability fingerprinting. *)

  val codegen_tag : unit -> string
  (** CUDA's schedule-cache codegen tag (gh-ocannl-2522), capturing graph capture, device debug,
      math policy, contraction pin, and PTX target. *)
end

(** HIP dialect descriptor, toolkit headers, and schedule-cache codegen tag. *)
module Hip : sig
  include DIALECT

  val header_prelude : string
  (** Unconditional HIP kernel prelude (half, bfloat16, guarded fp8 headers and math constants). *)

  val conditional_includes : (string * string) list
  (** Marker-to-directive pairs prepended only when a kernel mentions the marker (e.g. [rocwmma::]
      -> [#include <rocwmma/rocwmma.hpp>]). *)

  val prelude_headers : unit -> string list
  (** Header paths named by {!header_prelude}, for host capability fingerprinting. *)

  val conditional_headers : unit -> string list
  (** Header paths named by {!conditional_includes}, for host capability fingerprinting. *)

  val codegen_tag : ?facts:Backend_intf.backend_facts -> target_archs:string list -> unit -> string
  (** HIP's schedule-cache codegen tag (gh-ocannl-2522), capturing graph capture, device debug,
      target workarounds for [target_archs], the [/load-free-selects] version marker, the
      barrier-unroll fact from [facts] (defaulting to {!backend_facts}), math policy, contraction
      pin, and {!hip_extra_compile_options}. *)
end

(** Shared CUDA/HIP {!C_syntax.C_syntax_config} builder over a {!DIALECT} and its vendor builtin
    table. Hardware MMA, asynchronous copies, and accumulator residency stay in the backend
    libraries; the common scalar operator table lives here so fixes to narrow arithmetic reach both
    CUDA and HIP. *)
module Make (_ : sig
  include DIALECT

  val builtins : (string * string * string list) list
end) (_ : sig
  val procs : Low_level.t array
end) : C_syntax.C_syntax_config
