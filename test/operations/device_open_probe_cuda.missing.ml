let available = false
let unavailable () = failwith "CUDA device-open probe requires cudajit"
let with_open_hook ~init_barrier:_ ~open_barrier:_ _ = unavailable ()
let live_streams = unavailable
let printf_fifo_size ~ordinal:_ = unavailable ()
let num_devices = unavailable
let get_device_id_unwrapped ~ordinal:_ = unavailable ()
