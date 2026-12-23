(** The worker pool cc's parallel [Grid] loops run on: which cores it may use, and into how many
    chunks a loop is cut (gh-ocannl-530, docs/design/gh-ocannl-530-pool-uniformity.md).

    A value {!Cc_backend} re-exports is documented there. *)

val pool_decision : ?probes:Cc_toolchain.probes -> unit -> Utils.Cpu_topology.pool_decision

val pool_restriction : Utils.Cpu_topology.pool_decision Lazy.t
(** {!pool_decision} applied: forcing it restricts the process's affinity to the decided core class,
    or falls back to the unrestricted pool where that fails. Force it before the first [-fopenmp]
    library is loaded, since the OpenMP runtime sizes its team at load. *)

val effective_pool_width : unit -> int
val pool_tag : unit -> string

val parallel_grid_chunks_setting : ?probes:Cc_toolchain.probes -> unit -> int
(** How many chunks a parallel [Grid] loop is cut into: [cc_parallel_chunks], or a multiple of the
    pool's width. *)

val pool_parallel_grid : unit -> bool
