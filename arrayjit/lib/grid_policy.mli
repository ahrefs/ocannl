(** CPU thread-pool Grid settings shared by the renderer and the sketch families. *)

open Base

val per_chunk_private_bytes_cap : Int.t lazy_t
(** The resolved [cc_grid_private_bytes_cap]: a [Grid] loop needing more per chunk stays serial. *)

val default_grid_min_updates : int
(** The default of [cc_grid_min_updates], the work floor of a pool-parallel [Grid] launch. *)

val grid_min_updates : unit -> Int.t
(** The resolved [cc_grid_min_updates]: a launch estimated below it renders serially; [0] admits
    all. *)

val parallel_grid_of_string : string -> [ `None | `Dispatch | `Openmp ] option
(** Parses a non-[auto] [cc_parallel_grid] mode token ([dispatch | openmp | none | false]), shared
    by {!explicit_parallel_grid} and the cc backend's probe cache. *)

val explicit_parallel_grid : unit -> [ `None | `Dispatch | `Openmp ] option
(** Config [cc_parallel_grid] as set explicitly; [None] for [auto], which resolves through the cc
    backend's compiler probe. Raises {!Utils.Invalid_config_value} on a setting outside
    [auto | dispatch | openmp | none | false]. Shared by the cc backend and the seeding's
    Grid-reachability check ([Sketch_families]). *)

val explicit_parallel_chunks : unit -> int option
(** Config [cc_parallel_chunks] as set explicitly to a positive count; [None] for auto (the default
    [0], or any count below 1), which the cc backend sizes from its worker pool. Raises
    {!Utils.Invalid_config_value} on a non-integer. Shared like {!explicit_parallel_grid}. *)
