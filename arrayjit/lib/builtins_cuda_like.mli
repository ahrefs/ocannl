(** The builtin definitions CUDA and HIP share (gh-ocannl-2666).

    They come in groups rather than as one table because a kernel's prelude keeps the order of the
    table it is selected from: [Builtins_cuda] and [Builtins_hip] concatenate the groups with their
    own entries between them, each in the order its preludes have. A definition both vendors need
    goes in a group here; one that a single vendor needs, or that the two spell differently beyond
    the prefix, goes in that vendor's file.

    [~prefix] is what the vendor's headers put before the names of the narrow float types: ["__nv_"]
    or ["__hip_"]. *)

type entry = string * string * string list
(** Key, definition, and the keys of the entries the definition uses. *)

val power_builtins : entry list
(** The integer and run-time floating power helpers alone, for the host emulation test. *)

val operator_builtins : entry list
(** The helpers of scalar operators: {!power_builtins}, saturation bounds and integer extrema. *)

val float_vector_types : entry list
(** [uint4x32_t] and the float and double vector types. *)

val integer_vector_types : entry list
(** The tile-MMA coordinate table, then the signed and 16-bit vector types. *)

val bfloat16x8_t : prefix:string -> entry

val unsigned_and_narrow_vector_types : prefix:string -> entry list
(** The remaining unsigned vector types, and the fp8 and half ones. *)

val uniform_draws : prefix:string -> entry list
(** The scalar uniform draws, and the [_vec] ones but for the four below. *)

val uint4x32_to_u8_uniform_vec : entry
val uint4x32_to_fp8_uniform_vec : entry

val wide_uniforms_lanes_and_counters : prefix:string -> entry list
(** The [uint32] and [uint64] [_vec] draws, the per-lane draws, the conversions to [uint4x32_t]
    counters, and Threefry. *)
