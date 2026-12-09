let available = false
let unavailable () = failwith "HIP device-open probe requires hipjit"
let with_open_hook ~init_barrier:_ ~open_barrier:_ _ = unavailable ()
let live_streams = unavailable
let printf_fifo_size ~ordinal:_ = unavailable ()
let num_devices = unavailable
let get_device_id_unwrapped ~ordinal:_ = unavailable ()
