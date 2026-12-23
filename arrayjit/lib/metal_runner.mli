(** The Metal backend's runner: one device's command queue, the command buffers committed to it, the
    events they signal, and when a failed one is reported (gh-ocannl-2083); beside it, the slab
    table its pools live in. No shader text here: [Metal_backend] renders, compiles and encodes, and
    hands every command buffer to {!commit_tracked} or {!commit_signalling}. *)

open Ir

type ullong = Unsigned.ULLong.t

module Backend_buffer : sig
  type buffer_ptr = Metal.Buffer.t [@@deriving sexp_of]
end

module Device_config : sig
  include module type of struct
    include Backend_buffer
  end

  type dev = Metal.Device.t [@@deriving sexp_of]

  type in_flight = { seq : int; what : string; runs_kernels : bool; buffer : Metal.CommandBuffer.t }
  (** A committed command buffer the host has not yet seen finish. *)

  type runner = {
    mutable owner_device_id : int option;
    queue : Metal.CommandQueue.t;
    log_buffer : Metal.LogState.log_buffer option;
    event : Metal.SharedEvent.t;
    mutable counter : ullong;
    mutable fused : (Metal.CommandBuffer.t * Metal.ComputeCommandEncoder.t) option;
    mutable committed : int;
    mutable in_flight : in_flight list;
    mutable failure : Metal_failure.command_buffer_failure option;
    mutable abandoned : string option;
  }
  [@@deriving sexp_of]
  (** [Metal_backend] creates the record and owns [fused], the open pass of a fissioned routine. The
      last four fields are this module's: written nowhere else once the runner exists. *)

  type event = { shared : Metal.SharedEvent.t; value : ullong; seq : int; owner : runner }
  [@@deriving sexp_of]
  (** A point in time on [owner]: the commit [seq], whose command buffer signals [value]. *)

  val name : string
end

module Device_stream :
  Backend_intf.Device_types
    with type dev = Device_config.dev
     and type runner = Device_config.runner
     and type event = Device_config.event

(** {1 Counters} *)

val allocated_memory : int Atomic.t
(** Bytes of the live slabs, over every device. *)

val command_buffers_committed : int Atomic.t
val command_buffers_reaped : int Atomic.t
val events_signaled : int Atomic.t

(** {1 Test hook} *)

(** What {!device_open_test_hook} is told: [Metal_backend.device_open_event]. *)
type device_open_event = Creating_queue | Waiting_for_open

val device_open_test_hook : (device_open_event -> unit) option ref
(** [Metal_backend.device_open_test_hook]. *)

(** {1 Commits and waits}

    A failure stays with the runner for the rest of the process. *)

val commit_tracked :
  ?runs_kernels:bool -> Device_config.runner -> what:string -> Metal.CommandBuffer.t -> int
(** Commits the buffer and keeps it until the host reads a final status for it. Returns its commit
    order; [what] names its work in a failure report. *)

val commit_signalling :
  Device_config.runner -> what:string -> Metal.CommandBuffer.t -> Device_config.event
(** {!commit_tracked}, with the buffer made to signal the next value of the runner's event. *)

val raise_on_failure : Device_config.runner -> unit
(** Reads every in-flight buffer's status, and raises [Metal_failure.Command_buffer_failed] for the
    runner's failure or [Backend_intf.Device_wedged] for an abandoned one. Called before each
    submission, ahead of allocating its command buffer. *)

val is_done : Device_config.event -> bool
(** Whether the event was signalled. Metal signals the events of the buffers it discards behind a
    failed one too, so this says nothing about success. *)

val sync : Device_config.event -> unit
(** Waits until every buffer committed up to the event has a final status, raising as
    {!raise_on_failure} does. No deadline. *)

val sync_until : Device_config.event -> clock:Mtime_clock.counter -> deadline:float -> bool
(** {!sync} bounded by [deadline], in seconds of [clock]. [false] when it passes with covered work
    unfinished, and the runner is then abandoned (gh-ocannl-2134). *)

(** {1 Pools} *)

val shared_resource_options : Metal.ResourceOptions.t
(** The storage mode of every buffer the backend allocates. *)

module Slab : sig
  include
    Backend_impl.Device_slab
      with type device = Device_stream.device
       and type buffer_ptr = Metal.Buffer.t

  val live_pools : unit -> int
  val pools_allocated : int Atomic.t
  val pools_freed : int Atomic.t
end
