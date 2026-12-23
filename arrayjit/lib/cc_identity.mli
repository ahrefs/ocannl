(** What cc's kernels and timings are keyed on: the digest of the resolved codegen configuration,
    the identity of the host and toolchain a timing was taken on, and the settings that enter a
    kernel's text.

    A value {!Cc_backend} re-exports is documented there. *)

type split_settings = { part_weight : int; jobs : int; unit_min_bytes : int }

val split_settings : unit -> split_settings
(** The configured split of a compile, or {!with_split_settings}'s. *)

val part_weight_setting : unit -> int
(** {!split_settings}' [part_weight], the only one of the three a cache key hashes, read without the
    other two. *)

val with_split_settings : split_settings -> (unit -> 'a) -> 'a

val check_lane_bounds_setting : unit -> bool
(** Whether kernels check a [_uniform_lane] call's lane operand (gh-ocannl-1867). *)

val codegen_tag : ?probes:Cc_toolchain.probes -> unit -> string
val host_capabilities : unit -> (string * string) list
val timing_identity : unit -> Ir.Backend_intf.timing_identity option
