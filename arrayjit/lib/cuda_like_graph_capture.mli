(** Graph capture for CUDA and HIP: a fissioned routine's segments captured into one driver graph
    and replayed, and the teardown of what that instantiates (gh-ocannl-488, gh-ocannl-2666 row H3).

    {b Order of release.} A captured graph (the template) is destroyed as soon as it is
    instantiated, or on the failure that ended its capture. Its exec is destroyed after a
    synchronization of the stream: on eviction, when a launch of it is refused memory, before the
    merge slab it reads is freed, by the routine's release, or at process exit. The device's stream
    is destroyed last. Kernel scratch is the vendor's: nothing here owns any. *)

type policy = {
  recording : (unit -> unit) -> unit;
      (** Runs the segments, during which a kernel launch is only recorded: the backend's launch
          path must neither back off nor wait. *)
  instantiating : 'a. (unit -> 'a) -> 'a;
      (** Runs the instantiation, retrying one that is refused device memory. *)
  after_launch : unit -> unit;
      (** After a graph launch was submitted. A failure here propagates: the work is on the stream,
          so it must not be submitted again. *)
  before_drop : unit -> unit;
      (** After a graph launch was refused device memory, before its exec is dropped. *)
}
(** Where the vendors differ in one routine's capture. Made afresh for each routine, since it may
    carry the routine's state. *)

type counts = {
  live : int;  (** Execs in the caches, those awaiting another attempt at destruction included. *)
  created : int;
  destroyed : int;
      (** Execs destroyed out of a cache: evicted, dropped, or by the teardown of the cache, at exit
          too. Not those that were in none, which the exit teardown or a finalizer destroys. *)
  launch_drops : int;
      (** Graph launches refused device memory. Counted before [before_drop], so also where that or
          the destruction after it fails. *)
}

module Make
    (B : Cuda_like_driver.Backend)
    (_ : sig
      val resolve_pool : B.device -> Backend_intf.buffer_loc -> B.Driver.Deviceptr.t
      val set_on_invalidate_merge_slab : (B.device -> unit) -> unit
    end) : sig
  (** The second argument is the backend's slab. Applying the functor sets its callback, so that a
      merge slab is never replaced under a graph that holds its address. It registers no exit
      handler: a backend does that itself, at its own place in the module initialization order. *)

  val counts : unit -> counts

  val sequence_segments :
    B.device ->
    stream_name:string ->
    name:string ->
    bindings:Indexing.lowered_bindings ->
    uses_merge_buffer:bool ->
    policy:policy ->
    Task.t list ->
    (Task.t * (unit -> unit)) option
  (** {!Backend_impl.Lowered_backend.sequence_segments} for the routine [name]: a task that replays
      a graph of the segments, and the release of its graphs. [None] for fewer than two segments, or
      where {!Cuda_like_config.graph_capture_enabled} is false. *)

  val exit_teardown_resource :
    after_stream:(B.device -> unit) -> B.device -> Utils.exit_teardown_resource
  (** The device's graphs, then its stream, for {!Utils.bounded_exit_teardown}. The stream is
      destroyed whatever the graphs' destruction raised; [after_stream] runs once it is. *)
end
