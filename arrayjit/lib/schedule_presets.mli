include Schedule_presets_intf.S with type schedule := Schedule_transforms.schedule

val gpu_schedule_workgroup_fill : unit -> int
(** Inputs to [Schedule.default_schedule_fingerprint]. *)

val lane_mode_keyword : ('a -> string) -> 'a option -> string
val lane_preamble_reduction_name : lane_preamble_reduction -> string
val gpu_lane_preamble_reduction : unit -> lane_preamble_reduction option
val serial_lanes_name : serial_lanes -> string
val gpu_lane_all_reduce_simdgroups : unit -> int option
