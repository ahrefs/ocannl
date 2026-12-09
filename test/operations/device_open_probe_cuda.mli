(** Raw CUDA Driver API hooks and queries for [device_open_race]. *)

val available : bool

type hook_counts = {
  init_calls : int;
  init_overlap : bool;
  set_limit_calls : int;
  stream_create_calls : int;
  barrier_overlap : bool;
  messages : string list;
}

val with_open_hook : init_barrier:bool -> open_barrier:bool -> (unit -> 'a) -> 'a * hook_counts
val live_streams : unit -> int
val printf_fifo_size : ordinal:int -> int
val num_devices : unit -> int
val get_device_id_unwrapped : ordinal:int -> int
