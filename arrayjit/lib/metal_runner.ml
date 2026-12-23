open Base
open Ir
module Me = Metal (* Alias for Metal module *)

type ullong = Unsigned.ULLong.t

let sexp_of_ullong x = Sexp.Atom (Unsigned.ULLong.to_string x)

module Backend_buffer = struct
  type buffer_ptr = Me.Buffer.t (* Use the payload type from metal.ml *)

  (* Provide a sexp_of for Me.Buffer.t *)
  let sexp_of_buffer_ptr = Me.Buffer.sexp_of_t
end

module Device_config = struct
  include Backend_buffer

  (* Represents a physical Metal device *)
  type dev = Me.Device.t

  let sexp_of_dev = Me.Device.sexp_of_t

  (* A committed command buffer the host has not yet seen finish. [seq] is its commit order on the
     runner's queue; [what] names its work in a failure report. *)
  type in_flight = { seq : int; what : string; runs_kernels : bool; buffer : Me.CommandBuffer.t }

  (* Represents a command queue + event for synchronization *)
  type runner = {
    mutable owner_device_id : int option;
    queue : Me.CommandQueue.t;
    log_buffer : (Me.LogState.log_buffer option[@sexp.opaque]);
    event : Me.SharedEvent.t; (* Use SharedEvent for signalling *)
    mutable counter : ullong; (* Next value to signal *)
    mutable fused : (Me.CommandBuffer.t * Me.ComputeCommandEncoder.t) option; [@sexp.opaque]
        (* While [Some], kernel launches encode into this open serial compute pass instead of
           committing their own command buffer — set for the span of one fissioned routine's segment
           batch by [sequence_segments]. Only the task running on this queue touches it. *)
    mutable committed : int; (* The [seq] of the latest commit. *)
    mutable in_flight : (in_flight list[@sexp.opaque]); (* Newest first; see [reap]. *)
    mutable failure : (Metal_failure.command_buffer_failure[@sexp.opaque]) option;
        (* The first failed command buffer, kept for the rest of the process, with [first_report]
           still [true] until it is first raised: see [raise_on_failure]. *)
    mutable abandoned : string option;
        (* gh-ocannl-2134: set when a bounded wait ([sync_until]) expired with this runner's work
           outstanding, for the rest of the process: [raise_on_failure] then refuses every wait and
           submission at once, before any command buffer is allocated. *)
  }
  [@@deriving sexp_of]

  (* Represents a point in time on a specific runner: [seq] is the commit of the command buffer that
     signals [value] *)
  type event = {
    shared : Me.SharedEvent.t;
    value : ullong;
    seq : int;
    owner : (runner[@sexp.opaque]);
  }
  [@@deriving sexp_of]

  let name = "metal"
end

module Device_stream = Backend_impl.Device_types_ll (Device_config)

(* Bring types into scope *)
open Device_config

(* Manual tracking for allocated memory and ownership/teardown counters. *)
let allocated_memory = Atomic.make 0
let command_buffers_committed = Atomic.make 0
let command_buffers_reaped = Atomic.make 0
let events_signaled = Atomic.make 0

(* Test-only (gh-ocannl-2764): told, on the calling domain, when a device open is about to create
   its command queue (inside the ordinal's initialization lock) and when one finds that lock
   held. *)
type device_open_event = Creating_queue | Waiting_for_open

let device_open_test_hook : (device_open_event -> unit) option ref = ref None

let track_allocation (buffer : Me.Buffer.t) =
  (* Relying on ARC + finalizer on the payload record *)
  let size = Me.Resource.get_allocated_size (Me.Buffer.super buffer) in
  Stdlib.Gc.finalise (fun _ -> ignore (Atomic.fetch_and_add allocated_memory (-size))) buffer;
  ignore (Atomic.fetch_and_add allocated_memory size)

(* --- Failed command buffers (gh-ocannl-2083) ---

   A command buffer that fails does not fail anything else, so the host has to look. What it finds
   there, on an Apple GPU (test/operations/metal_gpu_hang_failure):

   - A kernel the GPU watchdog kills ends in status [Error] ("Caused GPU Hang Error"), and the
   command buffers queued behind it are "Discarded (victim of GPU error/recovery)". - The discarded
   buffers' event signals are delivered anyway, so [waitUntilSignaledValue] returns as if the work
   had run, and it returned while the failing buffer still read [Scheduled]. The event alone would
   report success over stale data. - After a few failures Metal ignores the process's submissions
   ("Ignored (for causing prior/excessive GPU errors)"). An ignored signal is never delivered, so a
   wait on it alone never returns.

   So every commit goes through [commit_tracked], which keeps the buffer until the host reads a
   final status for it, and a wait ends only once it has read one for everything it covers. Status
   reads rather than [addCompletedHandler]: a ctypes block with an OCaml body is not safe to hand
   Metal (docs/agent-notes/backend-dialects-and-idents.md).

   A failure stays with the device for the rest of the process, like the [Multidev] scheduler's
   [dev_error]. Buffers already queued may be waiting for a signal that will never come, and
   [commandBuffer] blocks once 64 are outstanding, so more work on that queue can wedge the host.
   Reporting once would also let a best-effort [await] in cleanup swallow the only report.

   The report is a typed [Metal_failure.Command_buffer_failed] (gh-ocannl-2089), marked as the
   failure's first raise or a later one, and naming whether the buffer ran kernels: a tuner
   candidate whose kernel the watchdog killed is then a typed decline of that candidate
   ([Metal_backend.Impl.classify_failure]), not an unattributed [Fatal]. The search still ends: the
   decline may have written buffers, and the device takes no more work. A later raise of the same
   failure is the device's state, not the waited-for work's, and stays unclassified. *)
let commit_tracked ?(runs_kernels = false) runner ~what buffer =
  Me.CommandBuffer.commit buffer;
  Atomic.incr command_buffers_committed;
  let seq = runner.committed + 1 in
  runner.committed <- seq;
  runner.in_flight <- { seq; what; runs_kernels; buffer } :: runner.in_flight;
  seq

(* How long the report of a failure waits for older buffers still reading as unfinished. *)
let victim_grace_seconds = 1.

(* Reads every in-flight buffer once and drops the finished ones. All of them, not only the oldest:
   an old buffer waiting on a signal that was ignored never finishes, and the buffer that explains
   it is a newer one. The report is the oldest failure, since the buffers behind a hang are only its
   victims. Statuses arrive independently, so a victim may read [Error] while the kernel that caused
   it does not yet: a failure with older buffers unfinished waits for them, within the grace. *)
let rec reap ?deadline runner =
  let oldest_failed = ref None in
  runner.in_flight <-
    List.filter runner.in_flight ~f:(fun tracked ->
        let status, injected =
          match Metal_failure.For_testing.status_for_reap ~what:tracked.what with
          | Some Pending -> (Me.CommandBuffer.Status.Scheduled, None)
          | Some (Error error) -> (Me.CommandBuffer.Status.Error, Some error)
          | None -> (Me.CommandBuffer.get_status tracked.buffer, None)
        in
        Me.CommandBuffer.Status.(
          match status with
          | Completed ->
              Atomic.incr command_buffers_reaped;
              false
          | Error ->
              oldest_failed := Some (tracked, injected);
              true
          | NotEnqueued | Enqueued | Committed | Scheduled -> true));
  match (runner.failure, !oldest_failed) with
  | None, Some (failed, injected) ->
      let now = Unix.gettimeofday () in
      let deadline = Option.value deadline ~default:(now +. victim_grace_seconds) in
      if (List.last_exn runner.in_flight).seq = failed.seq || Float.(now >= deadline) then
        let { what; runs_kernels; _ } = failed in
        let error =
          match injected with
          | Some error -> error
          | None -> Me.CommandBuffer.get_error failed.buffer
        in
        runner.failure <- Some { Metal_failure.what; runs_kernels; error; first_report = true }
      else (
        Unix.sleepf 0.001;
        reap ~deadline runner)
  | _ -> ()

(* Raised typed (gh-ocannl-2089), so [Metal_backend.Impl.classify_failure] can read it: only the
   first raise is marked [first_report], since every later one is the device's state, not the
   waited-for work's. *)
let raise_on_failure runner =
  Option.iter runner.abandoned ~f:(fun detail ->
      raise (Backend_intf.Device_wedged { device = "metal runner"; detail }));
  reap runner;
  Option.iter runner.failure ~f:(fun failure ->
      runner.failure <- Some { failure with first_report = false };
      raise (Metal_failure.Command_buffer_failed failure))

let is_done event =
  let current_value = Me.SharedEvent.get_signaled_value event.shared in
  Unsigned.ULLong.compare current_value event.value >= 0

(* How long one wait for an event lasts before the host looks at the command buffers again. The wait
   returns as soon as the event fires, so this bounds only how late a failure is noticed. *)
let failure_poll_ms = Unsigned.ULLong.of_int 100

let sync event =
  let runner = event.owner in
  let rec wait_for_signal () =
    raise_on_failure runner;
    if
      (not (is_done event))
      && not
           (Me.SharedEvent.wait_until_signaled_value event.shared ~value:event.value
              ~timeout_ms:failure_poll_ms)
    then wait_for_signal ()
  in
  wait_for_signal ();
  (* With the event fired, nothing covered here waits for a signal of this runner, so these end. *)
  List.iter (List.rev runner.in_flight) ~f:(fun tracked ->
      if tracked.seq <= event.seq then Me.CommandBuffer.wait_until_completed tracked.buffer);
  raise_on_failure runner

(* gh-ocannl-2235: backoff while [sync_until]'s [wait_for_buffers] waits for already-signaled
   command buffers to publish a final status. After the shared event wakes, Metal's host-side
   command-buffer status typically catches up within a few tens of polls (~10 us); a brief
   [Domain.cpu_relax] spin absorbs that lag without adding sleep latency to short kernels. If every
   covered buffer remains pending past the spin, exponential sleeps up to 10 ms keep the host core
   idle. The 10 ms cap is one-tenth of [failure_poll_ms] (100 ms) and one-hundredth of
   [victim_grace_seconds] (1 s), so post-signal failures are still noticed promptly relative to both
   bounds. *)
let buffer_poll_spin_count = 64
let buffer_poll_initial_sleep_s = 0.00025
let buffer_poll_max_sleep_s = 0.01

(* gh-ocannl-2134: [sync] bounded by the monotonic [deadline] (seconds of [clock]): [true] as [sync]
   returns, [false] once the deadline passes with covered work unfinished, which latches
   [runner.abandoned]. Both of [sync]'s waits are bounded: each event wait is capped by the time
   left (in slices of [failure_poll_ms]), and the covered buffers' completion, which [sync] waits
   for with [wait_until_completed], is read off their statuses instead. While covered buffers stay
   pending after the event signals, [wait_for_buffers] spins briefly then backs off in doubling
   sleeps up to [buffer_poll_max_sleep_s], clamped to [remaining ()] so it never sleeps past the
   deadline (gh-ocannl-2235). Every poll starts by reaping and raising a reported failure;
   completion is read before expiry, so a typed gh-ocannl-2089 hang report stays one, and work that
   finished while the host was descheduled is not abandoned. *)
let sync_until event ~clock ~deadline =
  let runner = event.owner in
  let remaining () = deadline -. (Mtime.Span.to_float_ns (Mtime_clock.count clock) /. 1e9) in
  let abandon () =
    runner.abandoned <-
      Some
        (Printf.sprintf "event %s of a bounded wait did not complete in time"
           (Unsigned.ULLong.to_string event.value));
    false
  in
  let rec wait_for_signal () =
    raise_on_failure runner;
    if is_done event then true
    else
      let left = remaining () in
      if Float.(left <= 0.) then abandon ()
      else
        let timeout_ms =
          Unsigned.ULLong.of_int
            (Int.max 1
               (Int.min
                  (Unsigned.ULLong.to_int failure_poll_ms)
                  (Float.iround_up_exn (left *. 1000.))))
        in
        if Me.SharedEvent.wait_until_signaled_value event.shared ~value:event.value ~timeout_ms then (
          raise_on_failure runner;
          true)
        else wait_for_signal ()
  in
  let covered_unfinished () =
    (* Failed buffers remain in flight. Surface the failure [reap] records before treating them as
       unfinished work, rather than spinning until the bounded wait expires (gh-ocannl-2209). *)
    raise_on_failure runner;
    List.exists runner.in_flight ~f:(fun tracked -> tracked.seq <= event.seq)
  in
  let rec wait_for_buffers ~spins_left ~sleep_s =
    if not (covered_unfinished ()) then true
    else
      let left = remaining () in
      if not Float.(left > 0.) then (
        (* A failure may become observable between this poll's reap and the deadline check. Give it
           precedence over latching abandonment, as before. *)
        raise_on_failure runner;
        abandon ())
      else if spins_left > 0 then (
        Stdlib.Domain.cpu_relax ();
        wait_for_buffers ~spins_left:(spins_left - 1) ~sleep_s)
      else (
        Unix.sleepf (Float.min sleep_s left);
        let next_sleep_s = Float.min buffer_poll_max_sleep_s (sleep_s *. 2.) in
        wait_for_buffers ~spins_left:0 ~sleep_s:next_sleep_s)
  in
  wait_for_signal ()
  && wait_for_buffers ~spins_left:buffer_poll_spin_count ~sleep_s:buffer_poll_initial_sleep_s

(* Makes [buffer] signal the next value of the runner's event, and commits it. *)
let commit_signalling runner ~what buffer =
  let value = Unsigned.ULLong.succ runner.counter in
  runner.counter <- value;
  Atomic.incr events_signaled;
  Me.CommandBuffer.encode_signal_event buffer (Me.SharedEvent.super runner.event) value;
  let seq = commit_tracked runner ~what buffer in
  { shared = runner.event; value; seq; owner = runner }

(* gh-ocannl-344: every pool uses Shared storage (unified memory, WriteCombined for CPU writes), so
   host transfers are a direct memcpy with no staging blit, and a context delta never splits across
   storage modes. Hazards are Untracked: at pool granularity Metal's automatic tracking would
   serialize kernels touching *disjoint* tnodes in the same slab (false dependencies); OCANNL's own
   writer-event machinery ([updating_for]) already expresses the true cross-kernel ordering. The
   per-tnode private/shared selection (gh-ocannl-320) is retired -- there is no replacement
   config. *)
let shared_resource_options =
  Me.ResourceOptions.(
    storage_mode_shared + cpu_cache_mode_write_combined + hazard_tracking_mode_untracked)

(* The Metal slab allocator: a private [(device_id, pool_id) -> Metal.Buffer.t] table backing the
   shared {!Backend_intf.Slab_alloc}. All pools are Shared/Untracked; [?mode] is ignored. *)
module Slab = struct
  open Backend_intf

  type device = Device_stream.device
  type buffer_ptr = Me.Buffer.t

  let pools : (int * int, buffer_ptr) Hashtbl.Poly.t = Hashtbl.Poly.create ()

  (* gh-ocannl-2791: the table is shared by every device of the backend, and several domains reach
     it when backend operations run on them at once ([slab_pools_race] drives it so; [Context]
     itself is not a concurrent interface, see the boundary beside its [link]). A Base hashtable is
     not domain-safe -- a lookup racing an insert or a resize can miss an existing key, and
     concurrent inserts into one bucket can lose one -- so, as in [Backend_impl.Make_slab] and the
     CUDA/HIP tables (gh-ocannl-2728), every access goes through [pools_mutex]. No Metal call,
     fault-injection hit or allocation tracking runs while it is held: a fault callback may read
     [has_pool] or [Context.merge_slab_state], which would re-enter the non-reentrant mutex. *)
  let pools_mutex = Stdlib.Mutex.create ()
  let with_pools f = Stdlib.Mutex.protect pools_mutex f
  let live_pools () = with_pools (fun () -> Hashtbl.length pools)
  let pools_allocated = Atomic.make 0
  let pools_freed = Atomic.make 0

  let alloc_pool (device : device) ~pool_id ~size_in_bytes =
    let key = (device.device_id, pool_id) in
    let size_in_bytes = max 1 size_in_bytes in
    (* Free-first replacement avoids holding old and new merge slabs simultaneously. Invalidate the
       complete ownership transaction before the fallible allocation sequence, matching CUDA/HIP and
       Make_slab. *)
    with_pools (fun () ->
        if Hashtbl.mem pools key then (
          if Int.equal pool_id merge_buffer_pool_id then
            invalidate_merge_slab device ~remove_slab_claim:(fun () -> Hashtbl.remove pools key)
          else Hashtbl.remove pools key;
          Atomic.incr pools_freed));
    if Int.equal pool_id merge_buffer_pool_id then
      Resource_fault_injection.hit
        ~artifact:(Merge_slab { device_id = device.device_id; size_in_bytes })
        Merge_slab_before_allocate;
    let buffer =
      try Me.Buffer.on_device device.dev ~length:size_in_bytes shared_resource_options
      with Failure msg when String.is_substring msg ~substring:"newBufferWithLength:options:" ->
        (* ocaml-metal raises Failure when newBufferWithLength:options: returns nil (e.g. length
           past maxBufferLength or memory pressure). Translate to the backend-independent typed
           refusal so probes and the tuner classify it like CUDA/HIP OOM. *)
        let free =
          try
            let attrs = Me.Device.get_attributes device.dev in
            let max_ws = Unsigned.ULLong.to_int attrs.recommended_max_working_set_size in
            let used = Atomic.get allocated_memory in
            if max_ws > 0 then Some (Int.max 0 (max_ws - used)) else None
          with _ -> None
        in
        raise
          (Schedule_outcome.Device_memory_exhausted
             { backend = Device_config.name; requested = size_in_bytes; free; detail = msg })
    in
    track_allocation buffer;
    Atomic.incr pools_allocated;
    with_pools (fun () ->
        if Int.equal pool_id merge_buffer_pool_id then
          commit_merge_slab device ~size_in_bytes ~install_slab_claim:(fun () ->
              Hashtbl.set pools ~key ~data:buffer)
        else Hashtbl.set pools ~key ~data:buffer)

  (* Rely on ARC and the finalizer attached in track_allocation for the actual reclamation, but
     still drop the private table entry on finalization so the strong reference is released
     (otherwise ARC can never reclaim a context's tnode buffers). Re-allocating a pool also
     overwrites the entry. The check, the removal and the count are one transaction, so two frees of
     one pool count it once. *)
  let free_pool =
    Some
      (fun (device : device) ~pool_id ->
        let key = (device.device_id, pool_id) in
        with_pools (fun () ->
            if Hashtbl.mem pools key then (
              Hashtbl.remove pools key;
              Atomic.incr pools_freed)))

  let has_pool (device : device) ~pool_id =
    with_pools (fun () -> Hashtbl.mem pools (device.device_id, pool_id))

  let find_pool (device : device) pool_id =
    with_pools (fun () -> Hashtbl.find_exn pools (device.device_id, pool_id))

  (* Every range filled by one blit pass in one command buffer, waited for once (gh-ocannl-1675): a
     command buffer per range waited for a GPU round trip each, about 0.5 ms on the M4 Max, which
     was a fifth of an all-hit link of a gpt2 train step (some 50 nodes zeroed). The wait stays: a
     later command buffer on the queue may overlap this one (untracked resources), and the host may
     write a neighbouring region of the same shared slab next. The buffers are looked up before
     encoding, so the table's lock is never held across a Metal call. *)
  let zero_ranges (device : device) ranges =
    if not (List.is_empty ranges) then (
      raise_on_failure device.runner;
      let ranges =
        List.map ranges ~f:(fun ({ pool_id; offset }, size_in_bytes) ->
            (find_pool device pool_id, offset, size_in_bytes))
      in
      let command_buffer = Me.CommandBuffer.on_queue device.runner.queue in
      let blit_encoder = Me.BlitCommandEncoder.on_buffer command_buffer in
      List.iter ranges ~f:(fun (buffer, offset, size_in_bytes) ->
          Me.BlitCommandEncoder.fill_buffer blit_encoder buffer
            { location = offset; length = size_in_bytes }
            ~value:0);
      Me.BlitCommandEncoder.end_encoding blit_encoder;
      sync (commit_signalling device.runner ~what:"a zero fill" command_buffer))

  let resolve_pool (device : device) { pool_id; offset = _ } : buffer_ptr =
    (* Resolve the slab [Me.Buffer.t] for [pool_id]. Metal buffers are objects, not raw pointers, so
       the byte [offset] is NOT folded into the handle here; callers apply it via blit
       source/destination offsets, or fold it into a GPU address for the kernel pointer table. *)
    find_pool device pool_id
end
