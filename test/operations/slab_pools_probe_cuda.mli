(** The CUDA backend's slab-pool table on device ordinal 0, for [slab_pools_race]. *)

val available : bool

val free_message : string
(** The driver hook's message for the binding's synchronous [mem_free], the one call [free_pool]
    makes. *)

val alloc_pool : pool_id:int -> size_in_bytes:int -> unit
val free_pool : pool_id:int -> unit
val has_pool : pool_id:int -> bool

val resolve : pool_id:int -> unit
(** Resolves the slab's address ([Slab.resolve_pool]) through [zero_ranges] over an empty range,
    which makes no driver call. Raises where the table has no entry for the slab. *)

val used_memory : unit -> int

val with_driver_hook : (string -> succeeded:bool -> unit) -> (unit -> 'a) -> 'a
(** [with_driver_hook on_call f] runs [f] with [on_call message ~succeeded] called after every
    driver call returns, before the binding checks its status, on the domain making it, chained
    after the hook already installed. [succeeded] is whether the driver reported success. An
    exception [on_call] raises escapes the binding's call, in place of the status check. *)
