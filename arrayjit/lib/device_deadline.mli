(** Bounded device waits and the driver watchdog. Utils reads the deadline at startup. *)

val finite_seconds_of_string : string -> float option
val parse_seconds : string -> float
val default_device_init_deadline : float
external device_init_deadline_supported : unit -> bool = "ocannl_device_init_deadline_supported"
val device_init_deadline_tag : string
val device_init_test_stall : (unit -> unit) option ref
val driver_init_test_stall : (unit -> unit) option ref
val poll_within : seconds:float -> (unit -> bool) -> bool
val with_device_init_deadline : seconds:float -> backend_name:string -> (unit -> 'a) -> 'a
