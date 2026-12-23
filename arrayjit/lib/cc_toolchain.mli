(** The C toolchain the cc backend builds kernels with: the compiler command, the flags, and what
    they give the target, each resolved from its setting or probed (once per process, and once per
    machine through the probe cache).

    A value {!Cc_backend} re-exports is documented there. *)

val name : string
(** The backend's name, in the rejections {!Cc_compile} raises and as [Cc_backend.name]. *)

type probed_pool_topology = {
  classes : Utils.Cpu_topology.core_class list;
  hypervisor : [ `Yes | `No | `Unknown ];
  effective : int;
  affinity_mask : int64 option;
}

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

val no_probes : probes

(** {2 The compiler and the probes that run it} *)

val compiler_command : ?probes:probes -> unit -> string
val compiler_executable_identity : string -> string

val cached_probe :
  ?validate:(string -> bool) -> name:string -> compute:(unit -> string) -> unit -> string
(** The answer of the probe [name], which runs the compiler: from the per-machine probe cache where
    it holds one [validate] accepts, else [compute]d and published there. Not memoized in process:
    the caller holds it in a [lazy]. *)

val remove_slot : string ref -> unit
(** Removes the temporary file a slot names and empties the slot; an empty slot, and the
    filesystem's refusal, are ignored. *)

val remove_slots : string ref list -> unit
(** {!remove_slot} on each; an interrupt is held until the rest are removed (gh-ocannl-2793). *)

val with_temporaries : (((unit -> string) -> string) -> 'a) -> 'a

(** {2 Flags} *)

val optimization_level : unit -> int

val fast_math_flag : unit -> string option
(** The expansion of [cc_backend_fast_math]; [None] when it is off. *)

val arch_flags : ?probes:probes -> unit -> string
val simd_flags : ?probes:probes -> unit -> string

val fp_contract_flag : ?probes:probes -> unit -> string option
(** What [cc_backend_fp_contract] adds to the compile, gcc's FMA-chain parameter included; [None]
    for the compiler's own default. *)

val contraction_off : ?probes:probes -> unit -> bool

val parallel_grid_syntax_setting : ?probes:probes -> unit -> [ `None | `Dispatch | `Openmp ]
(** The runtime a parallel [Grid] loop renders against: [cc_parallel_grid], or what the toolchain
    compiles and links. *)

val kernel_compiler_flag_settings : unit -> (string * string) list
(** The flags of {!kernel_compiler_flags}, in order, each after the setting it comes from. *)

val kernel_compiler_flags : unit -> string
val kernel_link_flags : string Lazy.t

(** {2 The target under those flags} *)

val fp16_arithmetic_support : ?probes:probes -> unit -> [ `None | `Promoted | `Native ]
(** No [_Float16], one whose arithmetic the compiler promotes to float, or native 16-bit vector
    arithmetic: [cc_fp16_arithmetic], or probed. *)

val has_native_fp16_arithmetic : unit -> bool

val avx512_target : unit -> bool
(** Whether the target has AVX-512 F, BW and VL. *)

val auto_vector_bytes : ?probes:probes -> unit -> int
val vector_bytes_setting : ?probes:probes -> unit -> int

val native_vector_file : unit -> int * int
(** The target's vector registers: their count and their width in bytes. *)

val vector_file_setting : ?probes:probes -> unit -> Ir.Vector_file.t
