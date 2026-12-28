(** Process-exit teardown under one timeout shared by all resources. *)

type exit_teardown_outcome = Torn_down | Disabled | Still_busy | Failed of exn
type exit_teardown_resource = { what : string; is_idle : unit -> bool; teardown : unit -> unit }

val default_exit_stream_teardown_timeout : float

val bounded_exit_teardown :
  read_timeout:(unit -> string) -> exit_teardown_resource list -> exit_teardown_outcome list

val exit_teardown_observer : (what:string -> exit_teardown_outcome -> unit) option ref
