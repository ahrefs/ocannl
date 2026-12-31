(** A kernel launch on CUDA and HIP: its arguments, its submission, and the back-off from a refusal
    of device memory (gh-ocannl-2666 row H3).

    {b What keeps an argument's memory alive.} The driver copies the arguments' values when it
    accepts a launch, but the device reads the memory they point to later.
    - Until a launch is accepted, the routine's task holds {!Make.buffers}, and so the base pointer
      of each slab. The merge slab's base is resolved at each launch; the argument list holds it,
      through every pause of the back-off.
    - From then on the stream holds the kernel and the argument list, until it is synchronized or
      found ready. A launch that was only recorded is held by its graph, and by the graph's exec.
      Both are the bindings' part.

    This is protection from a finalizer. An explicit free is ordered by whoever frees: after the
    device was awaited, and for a merge slab also after the graphs that read it were destroyed. *)

(** What a refused call asked of the device, for the refusal's message. Forced only on a refusal,
    and once for all the retries of a call. *)
type demand =
  | Sized of (int * string) Lazy.t
      (** The bytes and their description, forced before the free memory is queried. More bytes than
          the device has in total are not waited for. *)
  | Described of string Lazy.t
      (** For a demand that cannot be compared with the device's memory: every pause is taken.
          Forced after the query. *)

type counts = {
  retries : int;
      (** Refusals for which a retry was scheduled: counted before the pause, which can be
          interrupted. *)
  refusals : int;  (** Refusals that were raised to the caller. *)
}

val pauses : float list
(** The seconds waited before each retry. A call is attempted at most once more than there are
    pauses, so a device that keeps refusing is given up on. A call that never returns is not bounded
    here. *)

module Make
    (B : Cuda_like_driver.Backend)
    (_ : sig
      val resolve_pool : B.device -> Backend_intf.buffer_loc -> B.Driver.Deviceptr.t
    end)
    (_ : sig
      val issue : string
      (** The issue a refusal's message cites. *)

      val sleep : float -> unit
    end) : sig
  (** The second argument is the backend's slab. *)

  val counts : unit -> counts

  val with_memory_backoff : ?verb:string -> name:string -> demand:demand -> (unit -> 'a) -> 'a
  (** Runs a driver call that can be refused device memory before it submits any work: a launch, a
      graph's instantiation, a scratch allocation. A neighbour on the device can cause the refusal,
      and the call can succeed once it releases memory, so the call is retried after each of
      {!pauses}, with a line on stderr for each refusal. On giving up, the driver's own exception is
      raised: the sweep's serial rerun keys on its text ([tools/sweep.sh] [ENVIRONMENT_REFUSALS]).

      Only a refusal of memory is retried. Whatever can fail after a submission stays outside the
      call given here, or the work could be submitted twice. The free-memory query absorbs the
      driver's own errors alone (gh-ocannl-2850). *)

  type buffers
  (** A routine's buffers and the base pointers of their slabs. *)

  val resolve_buffers : B.device -> Backend_intf.ctx_buffers -> buffers
  (** Once, at link. A task that launches with these buffers has them in its [context_lifetime]. *)

  val args :
    B.device ->
    log_id:int ->
    buffers ->
    Indexing.lowered_bindings ->
    (string * Backend_intf.kparam_source) list ->
    B.Driver.Stream.kernel_param list
  (** One launch's arguments, in the order of the parameters. Reads the merge buffer and the
      bindings now, and validates the bound values. Refuses CUDA's serial scratch, which its backend
      appends itself, and Metal's pooled parameters. *)

  val submit :
    B.device ->
    B.Driver.Module.func ->
    launch:Low_level.launch_dims ->
    B.Driver.Stream.kernel_param list ->
    unit
  (** One launch on the device's stream, in the device's current context. *)

  val with_routine_log : log_id:int -> stream_name:string -> (unit -> unit) -> unit
  (** Runs a launch and, where routines log, hands the lines it prints under [log_id] to the
      stream's log. *)
end
