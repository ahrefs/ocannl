(** Stdout capture for routine logs. The caller decides when capture is enabled. *)

module Stdout_reader : sig
  val read_chunks :
    head:string ->
    prefix:string ->
    emit:(string -> unit) ->
    logged:([ `Record of string | `Nested of int ] -> unit) ->
    ((bytes -> len:int -> unit) -> unit) ->
    unit
  (** [read_chunks ~head ~prefix ~emit ~logged chunks] calls [chunks feed]. Each [feed bytes ~len]
      consumes the first [len] bytes of one read. Returning from [chunks] signals EOF. [emit]
      receives the program bytes after each chunk and at EOF. [logged] receives lines starting with
      the nonempty [prefix] (stripped) and nested window IDs in record order. [head] is the NUL-led
      marker header for this stream. *)
end

val captured_log_prefix : string ref

type captured_log_processor = { log_processor_prefix : string; process_logs : string list -> unit }

val add_log_processor : prefix:string -> (string list -> unit) -> unit
external flush_c_streams : unit -> unit = "ocannl_flush_c_streams"
val capture_stdout_logs : (unit -> 'a) -> 'a

val routine_log_window :
  to_stream_files:(unit -> bool) ->
  capture:((unit -> unit) -> unit) ->
  drain:(unit -> unit) ->
  (unit -> unit) ->
  unit
(** Consult [to_stream_files] only outside a live window. [capture] applies the caller's capture
    policy to the launch and drain together. *)
