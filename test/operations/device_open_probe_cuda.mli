(** Raw CUDA Driver API hooks and queries for [device_open_race]. *)

val available : bool

val with_open_hook :
  init_barrier:bool ->
  open_barrier:bool ->
  (unit -> 'a) ->
  'a * Device_open_probe_common.hook_counts

val live_streams : unit -> int
val printf_fifo_size : ordinal:int -> int
val num_devices : unit -> int
val get_device_id_unwrapped : ordinal:int -> int
