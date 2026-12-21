open Base
open Ir
module Tn = Tnode
module Lazy = Utils.Lazy
module Me = Metal (* Alias for Metal module *)
open Backend_intf

let with_select_rendering_policy ~policy f =
  Backend_intf.with_select_rendering_policy ~facts:Backend_intf.metal_facts ~policy f

let with_select_rendering ~blend f =
  Backend_intf.with_select_rendering ~facts:Backend_intf.metal_facts ~blend f

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_METAL_BACKEND=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_METAL_BACKEND"]

type ullong = Unsigned.ULLong.t

let sexp_of_ullong x = Sexp.Atom (Unsigned.ULLong.to_string x)

(* gh-ocannl-344: number of pool base-pointer parameters every pooled kernel declares. A routine may
   reach at most this many distinct pools (working delta + ancestor deltas + constant pools +
   merge); together with the slot table, static-index and merge params this stays well under Metal's
   ~31 argument-buffer binding limit, independently of the tensor-node count. A routine needing more
   distinct pools raises a clear error at link time. *)
let metal_max_pools = 16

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
   ([Impl.classify_failure]), not an unattributed [Fatal]. The search still ends: the decline may
   have written buffers, and the device takes no more work. A later raise of the same failure is the
   device's state, not the waited-for work's, and stays unclassified. *)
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

(* Raised typed (gh-ocannl-2089), so [Impl.classify_failure] can read it: only the first raise is
   marked [first_report], since every later one is the device's state, not the waited-for work's. *)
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

(* Module defining the backend. The exact public signature is sealed by metal_backend.mli. *)
module Impl = struct
  (* Include the device setup with types and allocation *)
  include Backend_impl.Device (Device_stream) (Slab)

  (* The concrete [buffer_ptr]/[buffer] + sexps for the impl-facing interface (no longer carried by
     the shared [Device_config_common]). *)
  include Backend_buffer

  (* gh-ocannl-2089: replaces the [None] [Backend_impl.Device] gives every backend. Only a failed
     command buffer's first report of a GPU hang is classified; see [Metal_failure]. *)
  let classify_failure = Metal_failure.classify_command_buffer_failure ~backend:Device_config.name

  (* The discovery snapshot and each ordinal's device are published only after initialization
     succeeds. Readers of the warm path and debug queries never need to take these locks. *)
  type 'a init_slot = { lock : Stdlib.Mutex.t; published : 'a option Atomic.t }

  let init_slot () = { lock = Stdlib.Mutex.create (); published = Atomic.make None }

  external reraise : exn -> 'a = "%reraise"

  (* [on_contended] runs, before blocking, when the slot is unpublished and its lock is held. The
     critical section is built before the lock is taken and entered with nothing allocated in
     between, as [Stdlib.Mutex.protect] does, so an asynchronous exception ([Sys.Break]) cannot
     leave the lock held. *)
  let get_or_init ?(on_contended = fun () -> ()) slot ~init =
    match Atomic.get slot.published with
    | Some value -> value
    | None -> (
        let critical () =
          match Atomic.get slot.published with
          | Some value -> value
          | None ->
              let value = init () in
              Atomic.set slot.published (Some value);
              value
        in
        if not (Stdlib.Mutex.try_lock slot.lock) then (
          on_contended ();
          Stdlib.Mutex.lock slot.lock);
        match critical () with
        | value ->
            Stdlib.Mutex.unlock slot.lock;
            value
        | exception e ->
            Stdlib.Mutex.unlock slot.lock;
            reraise e)

  (* A value computed on first use that several domains may ask for at once: [lazy] would raise
     [Lazy.Undefined] in a domain forcing a suspension another domain is still forcing
     (gh-ocannl-2764). Nothing is kept when [init] raises; the next call runs it again. *)
  let once init =
    let slot = init_slot () in
    fun () -> get_or_init slot ~init

  type discovery = { metal_devices : Me.Device.t array; open_devices : device init_slot array }

  let discovery : discovery init_slot = init_slot ()

  (* Keep discovery off the module initialization path so programs that never use Metal do not need
     its runtime. An empty snapshot lets [get_device] report the discovery failure that
     [Context.auto] can fall through on. *)
  let discover_devices () =
    get_or_init discovery ~init:(fun () ->
        let metal_devices = Me.Device.copy_all_devices () in
        let open_devices = Array.map metal_devices ~f:(fun _ -> init_slot ()) in
        { metal_devices; open_devices })

  let metal_devices () = (discover_devices ()).metal_devices

  (* Each device is its own single compute stream. The runner owns the queue and its captured log
     buffer, which Metal's native log handler fills from its dispatch threads. *)
  let spinup_runner metal_device =
    Option.iter !device_open_test_hook ~f:(fun hook -> hook Creating_queue);
    let queue, log_buffer =
      if Utils.debug_log_from_routines () then (
        let log_desc = Me.LogStateDescriptor.create () in
        Me.LogStateDescriptor.set_level log_desc Me.LogLevel.Debug;
        (* Capture all debug logs and above *)
        Me.LogStateDescriptor.set_buffer_size log_desc (1024 * 100);
        (* 100KB buffer *)
        let log_state = Me.LogState.on_device_with_descriptor metal_device log_desc in
        let log_buffer = Me.LogState.add_buffered_log_handler log_state in
        let queue_desc = Me.CommandQueueDescriptor.create () in
        Me.CommandQueueDescriptor.set_log_state queue_desc (Some log_state);
        (* The queue's OCaml value holds the log state through the descriptor's lifetime chain. *)
        let created_q = Me.CommandQueue.on_device_with_descriptor metal_device queue_desc in
        (created_q, Some log_buffer))
      else (Me.CommandQueue.on_device metal_device, None)
    in
    let event = Me.SharedEvent.on_device metal_device in
    {
      owner_device_id = None;
      queue;
      log_buffer;
      event;
      counter = Unsigned.ULLong.one;
      fused = None;
      committed = 0;
      in_flight = [];
      failure = None;
      abandoned = None;
    }

  let get_device ~(ordinal : int) : device =
    let { metal_devices; open_devices } = discover_devices () in
    let n = Array.length metal_devices in
    (* See the note in [Cuda_backend.get_device]: no Metal device at all is the discovery failure
       [Context.auto] falls through on; a bad ordinal is a caller error. *)
    if n = 0 then
      raise
      @@ Backend_intf.Backend_unavailable
           { backend = name; detail = "no Metal device on this system" };
    if ordinal < 0 || n <= ordinal then
      invalid_arg [%string "Metal_backend.get_device %{ordinal#Int}: invalid ordinal"];
    (* Discovery releases its lock before queue creation, which serializes only this ordinal. *)
    get_or_init open_devices.(ordinal)
      ~on_contended:(fun () ->
        Option.iter !device_open_test_hook ~f:(fun hook -> hook Waiting_for_open))
      ~init:(fun () ->
        let metal_device = metal_devices.(ordinal) in
        let runner = spinup_runner metal_device in
        let device = make_device metal_device runner ~ordinal in
        runner.owner_device_id <- Some device.device_id;
        device)

  let num_devices () = Array.length (metal_devices ())

  (* --- Event Handling --- *)
  let event_device_id event = event.owner.owner_device_id
  let is_done = is_done
  let sync = sync

  let will_wait_for context event =
    let device = context.device in
    let queue = device.runner.queue in
    raise_on_failure device.runner;
    let command_buffer = Me.CommandBuffer.on_queue queue in
    Me.CommandBuffer.encode_wait_for_event command_buffer
      (Me.SharedEvent.super event.shared)
      event.value;
    ignore (commit_tracked device.runner ~what:"a wait for another stream" command_buffer : int)

  (* Commits a command buffer signalling the device's event after all current work. *)
  let all_work device =
    raise_on_failure device.runner;
    let command_buffer = Me.CommandBuffer.on_queue device.runner.queue in
    commit_signalling device.runner ~what:"an all-work signal" command_buffer

  let rec await device =
    (* Signal an event after all current work and wait for it. This ensures all previously submitted
       command buffers complete. *)
    sync (all_work device);
    drain_logs device

  (* gh-ocannl-2134: [await] bounded; its own body because [is_idle] cannot see a failed buffer,
     which never signals. *)
  and bounded_await_body device ~seconds =
    let clock = Mtime_clock.counter () in
    sync_until (all_work device) ~clock ~deadline:seconds
    &&
    (drain_logs device;
     true)

  and drain_logs device =
    (* Drain the captured routine logs, if logging is on for this device. The event firing is a GPU
       timeline fact, while Metal hands log messages to the handler on the CPU side, so what matters
       here is that [sync] also waited for the signalling command buffer (the queue's last) to
       complete: no Metal document promises delivery by either point, and completion is the later of
       the two. test/operations/metal_routine_log_delivery pins that every message of the work is
       drained by then (it held 10 of 10 runs even without this wait). A message that does arrive
       later is not lost: it is in the next [await]'s drain. *)
    if Utils.debug_log_from_routines () then
      match device.runner.log_buffer with
      | Some log_buffer ->
          (* The drain detaches the batch: if writing it out raises, the batch is lost, never
             written twice. *)
          let entries, dropped = Me.LogState.drain_log_buffer log_buffer in
          let messages = List.map entries ~f:(fun (e : Me.LogState.log_entry) -> e.message) in
          let messages =
            if dropped > 0 then
              messages
              @ [
                  [%string
                    "[ocannl] %{dropped#Int} Metal routine log messages were dropped (allocation \
                     failure)"];
                ]
            else messages
          in
          if not (List.is_empty messages) then
            Utils.log_debug_routine_logs ~log_contents:messages ~stream_name:(get_name device)
      | None -> () (* No log buffer for this device, logging likely not enabled for it *)

  let bounded_await = Some bounded_await_body

  let is_idle device =
    (* FIXME: store the latest CommandBuffer with the device runner and check that it's completed *)
    let counter = device.runner.counter in
    let current_signaled = Me.SharedEvent.get_signaled_value device.runner.event in
    let expected_signaled = Unsigned.ULLong.pred counter in
    Unsigned.ULLong.equal current_signaled expected_signaled

  (* --- Configuration and Info --- *)
  let get_used_memory _device = Atomic.get allocated_memory
  let get_free_and_total_memory _device = None

  (* [Sexp.message]-shaped device entries, like every other backend's (gh-ocannl-710): the pairs
     used to sit one nesting level deeper, wrapped in a list of their own, which is the same
     information at a path no other backend's reader knows. See
     [Backend_intf.parse_static_properties] for the contract. *)
  let static_properties () =
    let device_properties =
      Array.mapi (metal_devices ()) ~f:(fun ordinal device ->
          let attributes = Me.Device.get_attributes device in
          Sexp.message "device"
            [
              ("device_name", Sexp.Atom attributes.name);
              ("device_ordinal", [%sexp_of: int] ordinal);
              ("registry_id", Sexp.Atom (Unsigned.ULLong.to_string attributes.registry_id));
              ( "max_buffer_length",
                Sexp.Atom (Unsigned.ULong.to_string attributes.max_buffer_length) );
              ( "max_threadgroup_memory_length",
                Sexp.Atom (Unsigned.ULong.to_string attributes.max_threadgroup_memory_length) );
              (* The launch-dimension limit the schedule layer gates against: all three components,
                 not just [width]. [width] alone feeds [hardware_limits.max_threads_per_workgroup]
                 (the thread product), while the triple feeds [max_workgroup_dims] (per-dimension,
                 gh-ocannl-679). Surfaced so a run on hardware can read back what the gates compare
                 against -- [bin/device_props.ml] prints exactly this (gh-ocannl-684). *)
              ( "max_threads_per_threadgroup",
                [%sexp_of: int * int * int]
                  ( attributes.max_threads_per_threadgroup.width,
                    attributes.max_threads_per_threadgroup.height,
                    attributes.max_threads_per_threadgroup.depth ) );
              ( "recommended_max_working_set_size",
                Sexp.Atom (Unsigned.ULLong.to_string attributes.recommended_max_working_set_size) );
              ("is_low_power", [%sexp_of: bool] attributes.is_low_power);
              ("is_headless", [%sexp_of: bool] attributes.is_headless);
              ("has_unified_memory", [%sexp_of: bool] attributes.has_unified_memory);
              (* Backend-global, not per-device: the allocation counter this backend maintains
                 across its devices. Kept on the entry (rather than promoted to a backend-level
                 child, which the dump's shape does not have) because a single-GPU Mac is the only
                 configuration where the two readings differ at all. *)
              ("total_memory", [%sexp_of: int] (Atomic.get allocated_memory));
              ( "supported_gpu_families",
                Sexp.List
                  (List.map attributes.supported_gpu_families ~f:(fun gpu_family ->
                       Me.Device.GPUFamily.sexp_of_t gpu_family)) );
            ])
    in
    Sexp.List (Sexp.Atom "metal_devices" :: Array.to_list device_properties)

  (* The OS build identifies Metal's bundled compiler/driver. A host UUID disambiguates the device's
     registry ID across machines sharing the same cache directory. *)
  let timing_identity (device : device) =
    Option.map (Utils.macos_timing_environment ()) ~f:(fun (host, os_build) ->
        let attributes = Me.Device.get_attributes device.dev in
        {
          Backend_intf.device_signature =
            Sexp.to_string
              (Sexp.List
                 [
                   Sexp.Atom host;
                   Sexp.Atom attributes.name;
                   Sexp.Atom (Unsigned.ULLong.to_string attributes.registry_id);
                   Sexp.List
                     (List.map attributes.supported_gpu_families ~f:Me.Device.GPUFamily.sexp_of_t);
                   [%sexp_of: bool] attributes.has_unified_memory;
                 ]);
          toolchain_signature = Option.map os_build ~f:(fun build -> Sexp.Atom build);
        })

  (* gh-ocannl-1638: the IORegistry's "gpu-core-count" of the GPU with this registry ID
     ([metal_iokit_stubs.c]); 0 where it has none. *)
  external gpu_core_count : int64 -> int = "ocannl_metal_gpu_core_count"

  let runtime_math_api =
    (* These instance methods were added in macOS 15. Query the runtime capability rather than the
       host OS version: this is the capability whose absence matters, and keeps macOS 14 on the
       legacy safe spelling without ever sending an unavailable selector. The selector vocabulary
       and all-or-nothing decision live in [Compiler_options.metal_math_api], injectable in its
       GPU-free test; [Metal_math_api_runtime] owns the one real query shared with the standalone
       probe. *)
    once Metal_math_api_runtime.get

  (* gh-ocannl-2406: Metal contraction pin, read per call so in-process changes apply to
     [hardware_limits], [C_syntax_config.compiler_contraction_off] and [render] alike. *)
  let metal_fp_contract_off () =
    Compiler_options.metal_fp_contract_off_of_string
      (Utils.get_global_arg ~default:"auto" ~arg_name:"metal_fp_contract")

  let metal_includes () =
    Compiler_options.metal_includes ~contraction_off:(metal_fp_contract_off ())

  let contraction_off () = Compiler_options.metal_includes_contraction_off (metal_includes ())

  (* Conservative per-workgroup device limits for the schedule layer (schedule-ir-optops §6):
     minimum across devices. [max_threads_per_threadgroup.width] is the device-level 1-D bound;
     a pipeline's [maxTotalThreadsPerThreadgroup] (checked when [link_proc] links the kernel) can
     restrict it further under register pressure. *)
  (* Memoized behind [lazy] to keep device queries off the module initialization path, and forced
     only by [once], which serializes the first callers. *)
  let hardware_limits =
    let suspended_limits =
      lazy
        (let min_over f =
           Array.map (metal_devices ()) ~f:(fun d -> f (Me.Device.get_attributes d))
           |> Array.min_elt ~compare:Int.compare
         in
         (* The Apple-silicon class (Apple7+: M1 and later). [for_all] is vacuously true on no
            devices, which would advertise this class on a machine that has no Metal device at all.
            Unreachable in practice (compiling needs a device), but it used to be impossible by the
            discovery assertion, so it is stated rather than assumed. *)
         let apple_silicon =
           (not (Array.is_empty (metal_devices ())))
           && Array.for_all (metal_devices ()) ~f:(fun d ->
               Me.Device.supports_family d Me.Device.GPUFamily.Apple7)
         in
         {
           Backend_intf.max_threads_per_workgroup =
             min_over (fun (a : Me.Device.attributes) -> a.max_threads_per_threadgroup.width);
           max_workgroup_memory_bytes =
             min_over (fun (a : Me.Device.attributes) ->
                 Unsigned.ULong.to_int a.max_threadgroup_memory_length);
           (* Metal exposes neither per-core threadgroup memory capacity nor max resident threads
              per core. *)
           workgroup_residency = [];
           max_thread_private_bytes = None;
           (* Per-dimension threadgroup caps (gh-ocannl-679): [maxThreadsPerThreadgroup] is a 3-D
              [MTLSize] and only its [width] was being read (as the thread-product cap above). Apple
              parts report the three components equal, so this row does not fire alone here; it is
              filled because a schedule is gated by the record, not by the backend's name, and a
              per-dimension cap left [None] silently exempts the dimension. *)
           max_workgroup_dims =
             (match
                ( min_over (fun (a : Me.Device.attributes) -> a.max_threads_per_threadgroup.width),
                  min_over (fun (a : Me.Device.attributes) -> a.max_threads_per_threadgroup.height),
                  min_over (fun (a : Me.Device.attributes) -> a.max_threads_per_threadgroup.depth)
                )
              with
             | Some x, Some y, Some z -> Some (x, y, z)
             | _ -> None);
           (* Metal's threadgroups-per-grid dimensions are not 16-bit like CUDA/HIP's gridDim.y/z;
              no practical cap to enforce here. *)
           max_bound_pools = Some metal_max_pools;
           max_grid_yz = None;
           (* [simdgroup_matrix], available on Apple7+ (M1 and later): the device-free descriptor
              [Metal_mma.capability], whose format triples correspond to the arm table the hooks
              consult ([Metal_mma.mma_accumulator], gh-ocannl-1246). *)
           mma = (if apple_silicon then Some Metal_mma.capability else None);
           simd_vector = Ir.Vector_file.none;
           native_fp16_arithmetic = false;
           simdgroup_width = Some 32;
           (* gh-ocannl-1124: measured true on the M4 Max; see the field. *)
           lane_scalar_recompute_cheap = true;
           (* gh-ocannl-1168: measured on the M4 Max -- heads of 64 and 128 on the cross-simdgroup
              all-reduce train 3-18% and 31% faster; see the field. *)
           lane_all_reduce_simdgroups = 4;
           online_softmax_auto_block = 16;
           worker_pool_tag = None;
           (* Recomputed per call below from {!Compiler_options.metal_regime_tag}: both the host's
              math API regime (gh-ocannl-1457) and [metal_fp_contract] (gh-ocannl-2406), the latter
              mutable within a process. *)
           codegen_tag = None;
           (* Advisory roofline envelope (gh-ocannl-491): documented rough constants for the
              Apple-silicon class ([Device.attributes] exposes no throughput numbers). Flops:
              mid-range M-series ~5 fp32 TFLOP/s — the model only ranks, so a class-typical number
              suffices. Bandwidth is a class CEILING per the [hardware_limits] contract
              (gh-ocannl-578): Ultra-tier unified memory reaches ~819 GB/s, and the previous
              mid-range 2.0e11 was demonstrably understated (a 4e11 B/s streaming rate is routine on
              an M4 Max), tripping the gh-514 agreement warning on every exact streaming row. *)
           peak_flops = Some 5.0e12;
           peak_memory_bandwidth = Some 1.0e12;
           (* gh-ocannl-1253: no ranking-score capacity until a Metal measurement (gh-ocannl-1404):
              the score charges distinct cells here. *)
           cache_capacity_bytes = None;
           max_resident_threads = None;
           cache_bandwidth = None;
           (* gh-ocannl-1442: the ranking score's own rates. The issue rate is the full-fill rate
              tools/calibrate_issue_rate.exe's launch sweep fits jointly with fill_threads below
              (gh-ocannl-1638; the two are one calibration): 2.21e12 on the M4 Max (40 GPU cores;
              2026-10-25, 20d048c3, largest relative residual 0.150), for the Apple-silicon class.
              The DRAM rate is unmeasured here. *)
           issue_rate = (if apple_silicon then Some 2.21e12 else None);
           dram_bandwidth = None;
           (* gh-ocannl-1495: unmeasured; simdgroup_load loads whole fragments. *)
           mma_rate = None;
           device_gather_rate = None;
           (* gh-ocannl-1479, gh-ocannl-1638: the launch fill. Metal publishes no GPU core count, so
              it is read from the IORegistry (the AGX accelerator's "gpu-core-count", by the
              device's registry ID), minimum over devices; [None] when any device has none (a
              non-AGX GPU). The threads per core at which scalar issue saturates is fitted by the
              launch sweep on the M4 Max (40 cores, 6 points, 5 latency-starved points left out;
              2026-10-25, 20d048c3), whose 512 x 512 calibration kernel is full under it. Both
              overridable by model_multiprocessors / model_fill_threads. *)
           multiprocessors =
             (let counts =
                Array.map (metal_devices ()) ~f:(fun d ->
                    gpu_core_count
                      (Unsigned.ULLong.to_int64 (Me.Device.get_attributes d).registry_id))
              in
              if Array.for_all counts ~f:(fun c -> c > 0) then
                Array.min_elt counts ~compare:Int.compare
              else None);
           fill_threads = (if apple_silicon then Some 320 else None);
           (* gh-ocannl-1639: unfitted -- no Metal window measured the ILP cap: the thread-only
              fill. *)
           fill_chains = None;
           (* gh-ocannl-1600: unmeasured; configured (model_transaction_rate), never advisory. *)
           transaction_rate = None;
           (* Metal exposes no per-device simdgroup width attribute; pricing falls back to
              [simdgroup_width]. *)
           device_wavefronts = [];
           workgroup_bytes_per_multiprocessor = None;
           (* gh-ocannl-1821: unmeasured; configured (model_staged_copy_rate), never advisory. *)
           staged_copy_rate = None;
           (* gh-ocannl-2280: unmeasured; configured (model_staged_idle_rate), never advisory. *)
           staged_idle_rate = None;
           (* gh-ocannl-2262: unfitted; configured (model_shared_load_rate,
              model_fill_lane_width). *)
           shared_load_rate = None;
           fill_lane_width = None;
           (* gh-ocannl-2516: unmeasured; configured (model_barrier_rate), never advisory. *)
           barrier_rate = None;
           (* gh-ocannl-1092: Apple Silicon M1-M4 [simdgroup_matrix] runs on the shader ALUs rather
              than a separate matrix coprocessor, so tensorized Metal kernels map to the scalar
              [peak_flops] ceiling (and follow any [model_peak_flops] override, unless a per-format
              [model_peak_mma_*] override is set). Reporting-only. *)
           mma_peak_f16 = None;
           mma_peak_bf16 = None;
           mma_peak_tf32 = None;
           mma_peak_fp8 = None;
           mma_uses_scalar_peak = apple_silicon;
         })
    in
    let codegen_tag () =
      Compiler_options.metal_regime_tag ~contraction_off:(contraction_off ()) (runtime_math_api ())
    in
    let limits = once (fun () -> Lazy.force suspended_limits) in
    fun () -> { (limits ()) with Backend_intf.codegen_tag = codegen_tag () }

  let get_global_debug_info () =
    let live_stream_logs =
      match Atomic.get discovery.published with
      | None -> 0
      | Some { open_devices; _ } ->
          Array.count open_devices ~f:(fun slot ->
              match Atomic.get slot.published with
              | Some device -> Option.is_some device.runner.log_buffer
              | None -> false)
    in
    Sexp.message "metal_global_debug"
      [
        ("live_pools", [%sexp_of: int] @@ Slab.live_pools ());
        ("pools_allocated", [%sexp_of: int] @@ Atomic.get Slab.pools_allocated);
        ("pools_freed", [%sexp_of: int] @@ Atomic.get Slab.pools_freed);
        ("live_stream_logs", [%sexp_of: int] live_stream_logs);
        ("command_buffers_committed", [%sexp_of: int] @@ Atomic.get command_buffers_committed);
        ("command_buffers_reaped", [%sexp_of: int] @@ Atomic.get command_buffers_reaped);
        ("events_signaled", [%sexp_of: int] @@ Atomic.get events_signaled);
      ]

  (* --- Copy Operations --- (transfers take {!Backend_intf.buffer_loc} and resolve to the concrete
     [Metal.Buffer.t] here, against the device's private pool table.) *)
  let offset_contents buffer ~offset =
    let contents = Me.Buffer.contents buffer in
    if offset = 0 then contents else Ctypes.(to_voidp (from_voidp uint8_t contents +@ offset))

  let from_host ~dst ~dst_loc hosted =
    (* Pools are Shared, so host transfer is a direct offset-aware memcpy. Avoid an asynchronous
       no-copy staging buffer here: the wrapped host pointer's lifetime/cache visibility is fragile
       and used to drop the non-zero pool offset round-trip on some systems. *)
    let dst_ptr = Slab.resolve_pool dst.device dst_loc in
    let size_in_bytes = Ndarray.size_in_bytes hosted in
    let host_fatptr = Ndarray.get_fatptr_not_managed hosted in
    let (Ctypes_static.CPointer dst_fatptr) = offset_contents dst_ptr ~offset:dst_loc.offset in
    if Ctypes_ptr.Fat.compare dst_fatptr host_fatptr <> 0 then
      Ctypes_memory_stubs.memcpy ~dst:dst_fatptr ~src:host_fatptr ~size:size_in_bytes

  let to_host ~src ~src_loc hosted =
    (* Pools are Shared, so host transfer is a direct offset-aware memcpy. *)
    let src_ptr = Slab.resolve_pool src.device src_loc in
    let size_in_bytes = Ndarray.size_in_bytes hosted in
    let host_fatptr = Ndarray.get_fatptr_not_managed hosted in
    let (Ctypes_static.CPointer src_fatptr) = offset_contents src_ptr ~offset:src_loc.offset in
    if Ctypes_ptr.Fat.compare src_fatptr host_fatptr <> 0 then
      Ctypes_memory_stubs.memcpy ~dst:host_fatptr ~src:src_fatptr ~size:size_in_bytes

  (* The merge buffer is the device's reserved single-tenant pool (id [merge_buffer_pool_id]); grow
     it in place when a larger node arrives ([Slab.alloc_pool] overwrites the reserved entry). *)
  let opt_alloc_merge_buffer ~size_in_bytes (device : device) : unit =
    if device.merge_buffer_capacity < size_in_bytes || Option.is_none !(device.merge_buffer) then
      Slab.alloc_pool device ~pool_id:merge_buffer_pool_id ~size_in_bytes

  let device_to_device tn ~into_merge_buffer ~dst_loc ~dst ~src_loc ~src =
    let size_in_bytes = Tn.size_in_bytes_peek tn in
    let src_ptr = Slab.resolve_pool src.device src_loc in

    let memcpy ~dst_ptr ~dst_offset =
      (* Always use explicit copy as Metal doesn't have peer-to-peer memory access like CUDA *)
      let runner = dst.device.runner in
      raise_on_failure runner;
      let command_buffer = Me.CommandBuffer.on_queue runner.queue in
      let blit_encoder = Me.BlitCommandEncoder.on_buffer command_buffer in
      Me.BlitCommandEncoder.copy_from_buffer blit_encoder ~source_buffer:src_ptr
        ~source_offset:src_loc.offset ~destination_buffer:dst_ptr ~destination_offset:dst_offset
        ~size:size_in_bytes;
      Me.BlitCommandEncoder.end_encoding blit_encoder;
      ignore (commit_tracked runner ~what:"a device-to-device copy" command_buffer : int)
    in

    match (into_merge_buffer, dst_loc) with
    | No, None -> invalid_arg "Metal_backend.device_to_device: missing dst_loc"
    | No, Some dst_loc ->
        memcpy ~dst_ptr:(Slab.resolve_pool dst.device dst_loc) ~dst_offset:dst_loc.offset
    | Copy, _ ->
        opt_alloc_merge_buffer ~size_in_bytes dst.device;
        let loc = Option.value_exn ~here:[%here] !(dst.device.merge_buffer) in
        memcpy ~dst_ptr:(Slab.resolve_pool dst.device loc) ~dst_offset:loc.offset

  (* --- Compilation and Linking --- *)
  (* gh-ocannl-1605: a library compiled for one device, with the function and compute pipeline state
     of each kernel it holds, created on a kernel's first link and kept beside the library
     ([pipeline_of]). It is what a kernel code cache entry answers, so a kernel an earlier compile
     produced skips both the library compile and the pipeline creation -- the larger share of a
     Metal link. *)
  type program = {
    library : (Me.Library.t[@sexp.opaque]);
    pipelines : ((string, Me.Function.t * Me.ComputePipelineState.t) Hashtbl.t[@sexp.opaque]);
    pipelines_lock : (Stdlib.Mutex.t[@sexp.opaque]);
  }
  [@@deriving sexp_of]

  let new_program library =
    { library; pipelines = Hashtbl.create (module String); pipelines_lock = Stdlib.Mutex.create () }

  (* gh-ocannl-1440: the programs a code value's first link resolved its kernels to, on the device
     it linked for, each with the symbol its kernel is looked up by. A later link of the same code
     ([Context.link]) reuses them: Metal's device compile happens at link, so without this a second
     link would compile the source a second time. Per code value, so it lives exactly as long as the
     code (one a search keeps, or a linked routine's), whatever the kernel code cache evicts. *)
  type resolved_memo = (Me.Device.t * (program * string) array) option ref

  let sexp_of_resolved_memo _ = Sexp.Atom "<resolved kernels>"

  (* What a link needs to compile any subset of a code value's kernels: Metal compiles at link, when
     a device is available, so the rendering is retained ([Compile_driver.render_batch]). *)
  type kernels = {
    artifact_name : string;  (** The name the routine's [.metal] artifact is written under. *)
    source : string;  (** Every kernel, in batch order: the routine's full source. *)
    symbols : string array;  (** Each kernel's emitted name. *)
    given_names : string array;
        (** The names the caller asked for: a link-time compile attributes a name-caused failure to
            them (gh-ocannl-707). *)
    assemble : (int list -> string[@sexp.opaque]);
    key_text : (int -> string[@sexp.opaque]);
    routine_logging : bool;
        (** Whether the source was rendered with routine logging ([Utils.debug_log_from_routines]):
            the compile option that has to agree with the text. Read when the source is rendered,
            since a link is a stage of its own (gh-ocannl-852) and the setting can have changed by
            then. *)
    resolved : resolved_memo;
  }
  [@@deriving sexp_of]

  type code = {
    kernels : kernels;
    func_name : string;
    kparams : (string * kparam_source) list;
    bindings : Indexing.unit_bindings;
    launch : Low_level.launch_dims;
  }
  [@@deriving sexp_of]

  type code_batch = {
    batch_kernels : kernels;
    funcs : (string * (string * kparam_source) list * Low_level.launch_dims) array;
        (* func_name * kparams * launch dims *)
    bindings : Indexing.unit_bindings;
  }
  [@@deriving sexp_of]

  module C_syntax_config (Input : sig
    val procs : Low_level.t array
  end) =
  struct
    include C_syntax.Pure_C_config (struct
      let procs = Input.procs
      let full_printf_support = false
    end)

    open PPrint (* Open PPrint locally *)
    open Indexing.Doc_helpers (* Open our helpers *)

    let main_kernel_prefix = "kernel"
    let buffer_prefix = "device "
    let buffer_suffix = fun ~pos -> " [[buffer(" ^ Int.to_string pos ^ ")]]"

    (* Signed index arithmetic (docs/design/signed-index-precision.md). *)
    let arg_int_prefix =
      if Utils.settings.large_models then "const int64_t& " else "const int32_t& "

    (* gh-ocannl-344: pass materialized tensor nodes through [metal_max_pools] bound pool buffers +
       a slot table instead of one buffer per tnode, so a kernel reaching hundreds of nodes stays
       under Metal's ~31 argument-buffer binding limit. [link_proc] binds the pools and fills the
       slots. *)
    let ptr_param_style = `Pooled metal_max_pools

    let extra_args =
      [
        "uint3 gid [[threadgroup_position_in_grid]]";
        "uint3 lid [[thread_position_in_threadgroup]]";
        "uint ocannl_simdgroup [[simdgroup_index_in_threadgroup]]";
        "uint ocannl_simd_lane [[thread_index_in_simdgroup]]";
      ]

    (* Hardware axis bindings (docs/design/axis-types-for-loops.md §5): [Grid] loops bind
       threadgroup positions, [Workgroup] loops thread-in-threadgroup positions, both already passed
       via [extra_args]. The binding site casts to the signed [loop_index_type]. *)
    let hardware_index ~kind ~slot =
      let reg = match kind with `Grid -> "gid" | `Workgroup -> "lid" in
      match slot with
      | 0 -> Some (reg ^ ".x")
      | 1 -> Some (reg ^ ".y")
      | 2 -> Some (reg ^ ".z")
      | _ -> None

    (* Sibling nests can exchange device cells between lanes: in particular, distributed zeroing
       precedes the lane-0 Tile_mma fallback. Fence device writes as well as shared tile storage
       (gh-ocannl-963); a threadgroup-only fence does not order that exchange. *)
    let barrier_syntax =
      Some "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"

    let shared_decl_prefix = Some "threadgroup "
    let compiler_contraction_off = contraction_off

    (* Metal rounds each [threadgroup] array up to 4 bytes (measured on an M4 Max, gh-ocannl-1226:
       two odd-length [half] tiles whose exact sizes total the limit make pipeline creation request
       4 bytes more), so the schedule-level estimate rounds each allocation the same way
       (gh-ocannl-1330). *)
    let workgroup_allocation_alignment = 4

    (* gh-ocannl-2426: Metal's [staticThreadgroupMemoryLength] rounds the kernel's 4 B-rounded total
       up to 16 B, distinct from pipeline creation's 4 B per-array request above. Measured on
       mac-studio (M4 Max, run 20261122T165750Z-3778) and pinned in
       [test/operations/compiled_workgroup_bytes.ml]: the 9x21, 9x11 and 9x17 f16 fused products
       (charged 4476, 4296, 4404 B) reported 4480, 4304 and 4416 B (4304 % 32 = 16, ruling out a
       coarser granule); two-array probes of 17+15 B (exact 32, 4 B-charged 36) and 17+17 B (exact
       34, 4 B-charged 40) both report 48 B, distinguishing a 16 B kernel-total rounding of the 4
       B-rounded sum from both 16 B per-array rounding (64 B) and 16 B rounding of the exact sum (32
       B). *)
    let workgroup_reporting_granule = 16

    (* Warp-shuffle rendering of [Workgroup_reduce] accumulation loops (gh-ocannl-462):
       [ocannl_shfl_xor] wraps [simd_shuffle_xor] (builtins_metal.ml). Apple-silicon simdgroups are
       32 threads wide (the same width [mma_syntax] relies on). *)
    let warp_size = 32

    (* MSL is Clang-based C++: [__restrict] applies to the pooled per-node pointers, which address
       disjoint slab sub-ranges (gh-ocannl-164). No vectorization pragmas / stack-array alignment:
       the GPU payoff is memory transactions — eligible [Vectorized] loops render 128-bit packed
       loads/stores through the [float4]-payload pack structs (gh-ocannl-463). *)
    let restrict_keyword = "__restrict"

    (* Metal shader-compiler miscompilation workaround; see {!C_syntax.C_syntax_config} and the
       standalone repro [benchmarks/runners/ocannl/bench_metal_bug.ml]. *)
    let volatile_serial_accumulation = true
    let vectorize_pragma = []
    let aligned_local_attr = None

    (* gh-ocannl-2473: AGX can store half bits in a thread-private [bfloat] array. A cell with no
       implicit scalar conversion keeps accidental unencoded accesses loud. *)
    let private_array_cell : Ops.prec -> C_syntax.private_array_cell option = function
      | Ops.Bfloat16_prec _ ->
          Some
            {
              cell_type = "ocannl_bf16_cell";
              load_cell = "ocannl_bf16_load_cell";
              store_cell = "ocannl_bf16_store_cell";
            }
      | _ -> None

    (* 16-byte packs that only move data: no vector arithmetic, so no register tile and no count. *)
    let vector_file = { Vector_file.bytes = 16; registers = 0 }
    let vector_style = `Packed_struct
    let builtin_param_guards = Some C_syntax.Cxx_guards
    let result_type_probes = C_syntax.Cxx_probes "inline"

    let ident_blacklist =
      ident_blacklist
      (* MSL is a C++14 dialect, so the C++ keywords are reserved here on top of the C ones
         {!Pure_C_config} contributes (gh-ocannl-686). *)
      @ C_syntax.cpp_keywords
      @ C_syntax.builtin_idents Builtins_metal.builtins
      @ [
          (* MSL address-space qualifiers and function attributes — highly plausible tensor
             labels *)
          "kernel";
          "device";
          "constant";
          "thread";
          "threadgroup";
          "threadgroup_imageblock";
          (* MSL function qualifiers. [fragment] is not merely a plausible label — the accumulator
             contraction mints it ([Schedule]'s [contract_around]), so every tensorized candidate
             whose fragment reaches a declaration would fail MSL parsing ("expected unqualified-id")
             rather than merely risking it. *)
          "vertex";
          "fragment";
          "visible";
          (* MSL primitive types that differ from C and would shadow type declarations *)
          "half";
          "uint";
          "ushort";
          "uchar";
          "ulong";
          "bfloat";
          (* MSL built-in variables *)
          "gid";
          "lid";
          "ocannl_simdgroup";
          "ocannl_simd_lane";
        ]

    (* gh-ocannl-1338: [metal_stdlib]'s global types and macros ([uint4] -- the storage type of
       every uint4x32 node --, [float4], [M_PI_F], [MAXFLOAT]) cannot be shadowed by, or expand
       into, a node's identifier. *)
    let node_ident_prefix = Backend_intf.metal_facts.node_ident_prefix

    (* gh-ocannl-707: the file-scope names [metal_stdlib] puts in the GLOBAL namespace, which a
       [kernel void <name>(] definition collides with ("redefinition of 'float4' as different kind
       of symbol", "expected unqualified-id"). Harvested empirically rather than by reading: every
       identifier token of the toolchain's [include/metal] headers was compiled as a kernel name
       through [MTLDevice newLibraryWithSource:] after [#include <metal_stdlib>] and [using
       namespace metal;] (the prelude's exact shape), bisecting batches of 64; what failed is below,
       as the grammar it instantiates. Functions are absent on purpose -- they live in namespace
       [metal] and C++ overloading lets a global kernel of the same name coexist with them ([dot],
       [exp], [clamp], [select], [simd_sum] all compiled) -- and so are the names other tables
       already hold: the C and C++ keywords, the C floor's macros and types, and this backend's own
       [ident_blacklist] above. *)
    let vendor_routine_idents =
      let scalars =
        [
          "bool";
          "char";
          "uchar";
          "short";
          "ushort";
          "int";
          "uint";
          "long";
          "ulong";
          "llong";
          "ullong";
          "half";
          "float";
          "double";
          "bfloat";
          "quad";
        ]
      in
      let float_kinds = [ "F"; "H"; "BF" ] in
      List.concat
        [
          (* Scalar type names, and the vector families over them ([float4], [packed_half2],
             [simd_uint3], [vector_bool8], ...). *)
          scalars;
          C_syntax.vector_type_names
            ~prefixes:[ ""; "packed_"; "simd_"; "simd_packed_"; "vector_" ]
            ~scalars ~widths:[ 2; 3; 4; 8; 16 ];
          (* Math constants per float kind: [M_PI_F], [M_SQRT2_H], [M_E_BF], ... *)
          List.concat_map
            [
              "1_PI";
              "2_PI";
              "2_SQRTPI";
              "E";
              "LN10";
              "LN2";
              "LOG10E";
              "LOG2E";
              "PI_2";
              "PI_4";
              "PI";
              "SQRT1_2";
              "SQRT2";
            ] ~f:(fun c -> List.map float_kinds ~f:(fun kind -> "M_" ^ c ^ "_" ^ kind));
          (* Float limits per kind: [FLT_MAX], [HALF_EPSILON], [BFLT_DIG], ... *)
          List.concat_map [ "FLT"; "HALF"; "BFLT" ] ~f:(fun kind ->
              List.map
                [
                  "DECIMAL_DIG";
                  "DIG";
                  "EPSILON";
                  "MANT_DIG";
                  "MAX";
                  "MAX_10_EXP";
                  "MAX_EXP";
                  "MIN";
                  "MIN_10_EXP";
                  "MIN_EXP";
                  "RADIX";
                ] ~f:(fun limit -> kind ^ "_" ^ limit));
          List.map float_kinds ~f:(fun kind -> "HUGE_VAL" ^ kind);
          [ "MAXFLOAT"; "MAXHALF"; "MAXBFLOAT" ];
          (* Integer limits. *)
          [
            "CHAR_BIT";
            "CHAR_MAX";
            "CHAR_MIN";
            "SCHAR_MAX";
            "SCHAR_MIN";
            "UCHAR_MAX";
            "SHRT_MAX";
            "SHRT_MIN";
            "USHRT_MAX";
            "INT_MAX";
            "INT_MIN";
            "UINT_MAX";
            "LONG_MAX";
            "LONG_MIN";
            "ULONG_MAX";
          ];
          (* The headers' own attribute macros. *)
          [
            "METAL_ALIGN";
            "METAL_ARG_UNIFORM";
            "METAL_ASM";
            "METAL_CONST";
            "METAL_CONST_ARG";
            "METAL_DEPRECATED";
            "METAL_ENABLE_IF";
            "METAL_EXPLICIT";
            "METAL_FUNC";
            "METAL_IMPLICIT";
            "METAL_INTERNAL";
            "METAL_MAYBE_UNDEF";
            "METAL_NON_NULL_RETURN";
            "METAL_NOTHROW";
            "METAL_OS_LOG_FORMAT";
            "METAL_PURE";
            "METAL_UNAVAILABLE";
            "METAL_VALID_COMPARE_EXCHANGE_FAILURE_ORDER";
            "METAL_VALID_COMPARE_EXCHANGE_SUCCESS_ORDER";
            "METAL_VALID_EXCHANGE_ORDER";
            "METAL_VALID_LEVEL_ARG";
            "METAL_VALID_LOAD_ORDER";
            "METAL_VALID_LOD_ARG";
            "METAL_VALID_MODIFY_ORDER";
            "METAL_VALID_RENDER_TARGET";
            "METAL_VALID_STORE_ORDER";
            "METAL_ZERO_ARG";
          ];
          (* Dialect keywords and global names outside the families above. [main] is the reserved
             entry point; [metal] and [simd] are namespaces. *)
          [
            "as_type";
            "coherent";
            "complex";
            "imaginary";
            "is_function_constant_defined";
            "main";
            "metal";
            "nullptr_t";
            "object_data";
            "ray_data";
            "simd";
          ];
        ]

    let metal_log_object_name = "os_log_default"

    let typ_of_prec = function
      | Ops.Byte_prec _ -> "uchar"
      | Ops.Uint16_prec _ -> "ushort"
      | Ops.Int32_prec _ -> "int"
      | Ops.Uint32_prec _ -> "uint"
      | Ops.Uint4x32_prec _ -> "uint4" (* Metal's uint4 type - 128-bit *)
      | Ops.Half_prec _ -> "half"
      | Ops.Bfloat16_prec _ -> "bfloat" (* Metal supports bfloat16 natively *)
      (* MSL has no fp8 type: an e5m2 node is stored as a byte, and [Builtins_metal]'s software
         codec bridges every load and store (see [compute_prec]). *)
      | Ops.Fp8_prec _ -> "uchar"
      | Ops.Single_prec _ -> "float"
      | Ops.Double_prec _ ->
          raise @@ Utils.User_error "Metal backend does not support double precision"
      | Ops.Int64_prec _ -> "long"
      | Ops.Uint64_prec _ -> "ulong"
      | Ops.Void_prec -> "void"

    let supports_f64 = false

    let vec_typ_of_prec ~length prec =
      match (prec, length) with
      | Ops.Single_prec _, 4 -> "float4_t"
      | Ops.Double_prec _, 2 ->
          raise @@ Utils.User_error "Metal backend does not support double precision"
      | Ops.Int32_prec _, 4 -> "int32x4_t"
      | Ops.Uint32_prec _, 4 -> "uint32x4_t"
      | Ops.Int64_prec _, 2 -> "int64x2_t"
      | Ops.Uint64_prec _, 2 -> "uint64x2_t"
      | (Ops.Byte_prec _ | Ops.Fp8_prec _), 16 -> "int8x16_t"
      | Ops.Uint16_prec _, 8 -> "uint16x8_t"
      (* [Set_from_vec] assigns elements directly, so bfloat16 blocks must contain native [bfloat]
         values rather than raw [ushort] bit patterns. *)
      | Ops.Bfloat16_prec _, 8 -> "bfloat16x8_t"
      | Ops.Half_prec _, 8 -> "half8_t"
      | _, 1 -> typ_of_prec prec
      | _ -> invalid_arg "Metal_backend.vec_typ_of_prec: invalid combination"

    (* The one combination resolver both MMA hooks consult, device-free in [Metal_mma] beside the
       descriptor it must correspond to (gh-ocannl-1246). *)
    let mma_accumulator = Metal_mma.mma_accumulator

    let simdgroup_fragment = function
      | Ops.Single_prec _ -> "simdgroup_float8x8"
      | Ops.Half_prec _ -> "simdgroup_half8x8"
      | Ops.Bfloat16_prec _ -> "simdgroup_bfloat8x8"
      | prec -> invalid_arg ("Metal_backend.simdgroup_fragment: " ^ Ops.prec_string prec)

    (* [(accumulator, a, b, destination)] fragment types of [mma_accumulator]'s arm. *)
    let mma_fragment_types ~d_prec ~a_prec ~b_prec =
      Option.map (mma_accumulator ~d_prec ~a_prec ~b_prec) ~f:(fun acc_prec ->
          ( simdgroup_fragment acc_prec,
            simdgroup_fragment a_prec,
            simdgroup_fragment b_prec,
            simdgroup_fragment d_prec ))

    let mma_arm = Metal_mma.mma_arm

    (* gh-ocannl-1456: how [Metal_mma.k_loop_lines], which both hooks render, loads its operands. *)
    let mma_operand_loads = Metal_mma.operand_loads
    let mma_operand_fragments = Metal_mma.operand_fragments

    (* gh-ocannl-2372: stage the converted destination boundary through a per-simdgroup 8x8 [float]
       scratch in [threadgroup] memory rather than elementwise [thread_elements()] through a
       coordinate table (gh-ocannl-1075). Each simdgroup owns 64 [float]s (256 B) indexed by
       [ocannl_simdgroup], and its 32 lanes widen/narrow their two cells via [ocannl_simd_lane]
       between [simdgroup_barrier(mem_flags::mem_threadgroup)] pairs around
       [simdgroup_load]/[simdgroup_store]. That keeps the accumulator out of [thread_elements()]
       while preserving the exact [(float)]/[(half)]/[(bfloat)] conversions, and requires no
       kernel-prologue initialization because every cell is written before it is read. One array per
       kernel serves every converted scope in sequence (gh-ocannl-1255). *)
    let mma_d_scratch_tile_elems = Metal_mma.tile * Metal_mma.tile
    let mma_d_scratch_prec = Ops.single
    let mma_simd_width = Metal_mma.capability.mma_simd_width

    (* Whether the destination boundary converts: the accumulator fragment type differs from the
       destination's. The one predicate behind the scratch, the boundary lines and the estimate. *)
    let mma_d_converts ~acc_frag ~d_frag = not (String.equal acc_frag d_frag)

    let triple_converts (d_prec, a_prec, b_prec) =
      match mma_fragment_types ~d_prec ~a_prec ~b_prec with
      | Some (acc_frag, _, _, d_frag) -> mma_d_converts ~acc_frag ~d_frag
      | None -> false

    let mma_d_scratch_elems ~workgroup_threads ~triples =
      if not (List.exists triples ~f:triple_converts) then 0
      else
        let simdgroups = Int.max 1 ((workgroup_threads + mma_simd_width - 1) / mma_simd_width) in
        simdgroups * mma_d_scratch_tile_elems

    let mma_kernel_prologue ~workgroup_threads ~triples =
      let elems = mma_d_scratch_elems ~workgroup_threads ~triples in
      if elems = 0 then []
      else
        let typ = typ_of_prec mma_d_scratch_prec in
        [
          Printf.sprintf "threadgroup %s ocannl_mma_dscr[%d];" typ elems;
          Printf.sprintf "threadgroup %s *__mma_dscr = ocannl_mma_dscr + ocannl_simdgroup * %d;" typ
            mma_d_scratch_tile_elems;
        ]

    (* The scratch's bytes, for the schedule-level shared-memory estimate (gh-ocannl-1205,
       gh-ocannl-2372): the same predicate and sizing helper as [mma_kernel_prologue], once per
       kernel (gh-ocannl-1255) and scaled by the workgroup's simdgroup count. *)
    let mma_kernel_workgroup_bytes ~workgroup_threads ~triples =
      mma_d_scratch_elems ~workgroup_threads ~triples * Ops.prec_in_bytes mma_d_scratch_prec

    let mma_d_boundary_lines ~dir ~acc_frag ~d_frag ~acc ~ldd ~mt ~nt =
      let tile = Metal_mma.tile in
      let ptr = Printf.sprintf "__mma_dp + __mi * %d * %d + __ni * %d" tile ldd tile in
      let frag = Printf.sprintf "%s[__mi][__ni]" acc in
      let inner =
        if not (mma_d_converts ~acc_frag ~d_frag) then
          [
            (match dir with
            | `Load -> Printf.sprintf "simdgroup_load(%s, %s, (ulong)%d);" frag ptr ldd
            | `Store -> Printf.sprintf "simdgroup_store(%s, %s, (ulong)%d);" frag ptr ldd);
          ]
        else
          let d_elem =
            match d_frag with
            | "simdgroup_half8x8" -> "half"
            | "simdgroup_bfloat8x8" -> "bfloat"
            | _ -> invalid_arg ("Metal_backend.mma_d_boundary_lines: unconverted " ^ d_frag)
          in
          let cell = Printf.sprintf "(%s)[(__e >> 3) * %d + (__e & 7)]" ptr ldd in
          let loop body =
            Printf.sprintf "  for (int __e = (int)ocannl_simd_lane; __e < %d; __e += %d) %s"
              mma_d_scratch_tile_elems mma_simd_width body
          in
          let sg_barrier = "  simdgroup_barrier(mem_flags::mem_threadgroup);" in
          [ "{ /* simdgroup converted d boundary: staged via ocannl_mma_dscr */" ]
          @ (match dir with
            | `Load ->
                [
                  loop (Printf.sprintf "__mma_dscr[__e] = (float)%s;" cell);
                  sg_barrier;
                  Printf.sprintf "  simdgroup_load(%s, __mma_dscr, (ulong)%d);" frag tile;
                  sg_barrier;
                ]
            | `Store ->
                [
                  Printf.sprintf "  simdgroup_store(%s, __mma_dscr, (ulong)%d);" frag tile;
                  sg_barrier;
                  loop (Printf.sprintf "%s = (%s)__mma_dscr[__e];" cell d_elem);
                  sg_barrier;
                ])
          @ [ "}" ]
      in
      [
        Printf.sprintf "for (int __mi = 0; __mi < %d; ++__mi) {" mt;
        Printf.sprintf "  for (int __ni = 0; __ni < %d; ++__ni) {" nt;
      ]
      @ List.map inner ~f:(fun line -> "    " ^ line)
      @ [ "  }"; "}" ]

    let mma_address_space = function
      | `Device -> Some "device"
      | `Shared -> Some "threadgroup"
      | `Thread | `Fragment _ -> None

    (* All three emission paths load A and B with [simdgroup_load]. The update-only path already has
       a destination fragment, while the other two also load/store D at the boundary. *)
    let mma_tile_fragments ~d_prec ~a_prec ~b_prec ~m ~n ~k ~d_layout ~a:(a_space, a_layout)
        ~b:(b_space, b_layout) =
      let tile = Metal_mma.tile in
      (* Metal has no [ldmatrix]-style load for swizzled storage (gh-ocannl-481). *)
      match
        (d_layout, a_layout, b_layout, mma_address_space a_space, mma_address_space b_space)
      with
      | `Plain, `Plain, `Plain, Some a_as, Some b_as
        when m % tile = 0 && n % tile = 0 && k % tile = 0 ->
          Option.bind (mma_fragment_types ~d_prec ~a_prec ~b_prec) ~f:(fun types ->
              Option.map (hardware_limits ()).Backend_intf.mma ~f:(fun _ -> (types, a_as, b_as)))
      | _ -> None

    (* Cooperative tile-MMA emission for [Low_level.Tile_mma] via MSL [simdgroup_matrix]
       (docs/design/tensorize-mma.md §4): fragment blocks of 8×8 tiles held jointly by the 32-thread
       simdgroup, loaded with [simdgroup_load] straight from [device] memory or [threadgroup] tiles
       (i.e. out of [Stage]'s shared staging), accumulated with [simdgroup_multiply_accumulate],
       stored once at the end — the accumulator fragments are resident across the whole [k] extent
       of the block statement. Transposed-stored operands ([ta]/[tb]) load with [simdgroup_load]'s
       [transpose_matrix] flag and swapped tile-offset arithmetic. Declines (fallback path) on: a
       precision combination [mma_fragment_types] does not resolve, extents not multiples of 8,
       thread-space (stack-array) operands (not loadable by [simdgroup_load]), and devices below the
       Apple7 family. *)
    let mma_syntax =
      Some
        (fun ~d_prec
          ~a_prec
          ~b_prec
          ~ta
          ~tb
          ~m
          ~n
          ~k
          ~d:(d_ptr, ldd, d_space, d_layout)
          ~a:(lda, a_space, a_layout)
          ~b:(ldb, b_space, b_layout)
        ->
          let tile = Metal_mma.tile in
          let fragments =
            mma_tile_fragments ~d_prec ~a_prec ~b_prec ~m ~n ~k ~d_layout ~a:(a_space, a_layout)
              ~b:(b_space, b_layout)
          in
          match (fragments, d_space) with
          | Some ((_acc_frag, a_frag, b_frag, _d_frag), a_as, b_as), `Fragment fragment ->
              let ptr_decl name aspace elem ptr =
                string (Printf.sprintf "%s %s *%s = " aspace elem name) ^^ ptr ^^ semi
              in
              let body_lines =
                Metal_mma.k_loop_lines ~a_frag ~b_frag ~acc:fragment ~ta ~tb ~lda ~ldb ~m ~n ~k
              in
              let body ~a_ptr ~b_ptr =
                ptr_decl "__mma_ap" (Printf.sprintf "const %s" a_as) (typ_of_prec a_prec) a_ptr
                ^^ hardline
                ^^ ptr_decl "__mma_bp" (Printf.sprintf "const %s" b_as) (typ_of_prec b_prec) b_ptr
                ^^ hardline
                ^^ separate_map hardline string body_lines
              in
              Some
                (fun ~a_ptr ~b_ptr ->
                  group
                    (string (Printf.sprintf "{ /* tile_mma fragment update %dx%dx%d */" m n k)
                    ^^ nest 2 (hardline ^^ body ~a_ptr ~b_ptr)
                    ^^ hardline
                    ^^ string "threadgroup_barrier(mem_flags::mem_threadgroup);"
                    ^^ hardline ^^ rbrace))
          | _ -> (
              match (fragments, mma_address_space d_space) with
              | Some ((acc_frag, a_frag, b_frag, d_frag), a_as, b_as), Some d_as ->
                  let mt = m / tile and nt = n / tile in
                  let ptr_decl name aspace elem ptr =
                    string (Printf.sprintf "%s %s *%s = " aspace elem name) ^^ ptr ^^ semi
                  in
                  (* Bracketing barriers: sibling statements (zeroing of [d], cooperative staging)
                     execute lane-partitioned, so the fragment loads must observe the other lanes'
                     writes, and later statements the stores. Uniform per the barrier-strength
                     validation. *)
                  let barrier =
                    "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"
                  in
                  let body_lines =
                    [ barrier; Printf.sprintf "%s __mma_acc[%d][%d];" acc_frag mt nt ]
                    @ mma_d_boundary_lines ~dir:`Load ~acc_frag ~d_frag ~acc:"__mma_acc" ~ldd ~mt
                        ~nt
                    @ Metal_mma.k_loop_lines ~a_frag ~b_frag ~acc:"__mma_acc" ~ta ~tb ~lda ~ldb ~m
                        ~n ~k
                    @ mma_d_boundary_lines ~dir:`Store ~acc_frag ~d_frag ~acc:"__mma_acc" ~ldd ~mt
                        ~nt
                    @ [ barrier ]
                  in
                  let body ~a_ptr ~b_ptr =
                    ptr_decl "__mma_dp" d_as (typ_of_prec d_prec) d_ptr
                    ^^ hardline
                    ^^ ptr_decl "__mma_ap" (Printf.sprintf "const %s" a_as) (typ_of_prec a_prec)
                         a_ptr
                    ^^ hardline
                    ^^ ptr_decl "__mma_bp" (Printf.sprintf "const %s" b_as) (typ_of_prec b_prec)
                         b_ptr
                    ^^ hardline
                    ^^ separate_map hardline string body_lines
                  in
                  Some
                    (fun ~a_ptr ~b_ptr ->
                      group
                        (string (Printf.sprintf "{ /* tile_mma %dx%dx%d */" m n k)
                        ^^ nest 2 (hardline ^^ body ~a_ptr ~b_ptr)
                        ^^ hardline ^^ rbrace))
              | _ -> None))

    (* Cross-[k_o] accumulator residency (gh-ocannl-480): one marked local tile becomes a
       simdgroup-fragment array whose load/store bracket the whole serial reduction. The nested
       [Tile_mma] calls see [`Fragment fragment] and therefore emit update-only MMA steps. *)
    let mma_fragment_syntax =
      Some
        (fun ~d_prec
          ~a_prec
          ~b_prec
          ~m
          ~n
          ~k
          ~fragment
          ~target:(d_ptr, ldd, d_space, d_layout)
          ~a:(_, a_space, a_layout)
          ~b:(_, b_space, b_layout)
          ~body
        ->
          let tile = Metal_mma.tile in
          let fragments =
            mma_tile_fragments ~d_prec ~a_prec ~b_prec ~m ~n ~k ~d_layout ~a:(a_space, a_layout)
              ~b:(b_space, b_layout)
          in
          match (fragments, mma_address_space d_space) with
          | Some ((acc_frag, _a_frag, _b_frag, d_frag), _, _), Some d_as ->
              let mt = m / tile and nt = n / tile in
              let barrier =
                "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"
              in
              let lines_before =
                [ barrier; Printf.sprintf "%s %s[%d][%d];" acc_frag fragment mt nt ]
                @ mma_d_boundary_lines ~dir:`Load ~acc_frag ~d_frag ~acc:fragment ~ldd ~mt ~nt
                @ [ "/* simdgroup fragment reduction body begins */" ]
              in
              let lines_after =
                [ "/* simdgroup fragment reduction body ends */" ]
                @ mma_d_boundary_lines ~dir:`Store ~acc_frag ~d_frag ~acc:fragment ~ldd ~mt ~nt
                @ [ barrier ]
              in
              let d_decl =
                string (Printf.sprintf "%s %s *__mma_dp = " d_as (typ_of_prec d_prec))
                ^^ d_ptr ^^ semi
              in
              Some
                (group
                   (string (Printf.sprintf "{ /* simdgroup fragment %dx%d across k_o */" m n)
                   ^^ nest 2
                        (hardline ^^ d_decl ^^ hardline
                        ^^ separate_map hardline string lines_before
                        ^^ hardline ^^ body () ^^ hardline
                        ^^ separate_map hardline string lines_after)
                   ^^ hardline ^^ rbrace))
          | _ -> None)

    let metal_prec_suffix_float = function
      | Ops.Byte_prec _ -> ""
      | Ops.Uint16_prec _ -> ""
      | Ops.Int32_prec _ -> ""
      | Ops.Uint32_prec _ -> ""
      | Ops.Uint4x32_prec _ -> "" (* No specific suffix for uint4 *)
      | Ops.Half_prec _ -> "h"
      | Ops.Bfloat16_prec _ -> "bf" (* Verified: [0.0bf] is a bfloat literal MSL accepts. *)
      (* Not a capability limit but an invariant: [compute_prec] maps fp8 to f32, so no operator is
         ever rendered at fp8 and no fp8 literal is ever spelled. *)
      | Ops.Fp8_prec _ ->
          invalid_arg "Metal_backend: fp8 arithmetic renders at single precision (compute_prec)"
      | Ops.Single_prec _ -> "f"
      | Ops.Double_prec _ ->
          raise @@ Utils.User_error "Metal backend does not support double precision"
      (* A suffix on a FLOAT literal: [l] and [ul] are integer suffixes, and [1.0l] reads as a [long
         double] literal, which MSL lacks -- the 64-bit integer [Recip] and [Satur01_gate] arms
         crashed the Metal compiler service (gh-ocannl-1731). An unsuffixed literal converts like
         the other integer precisions' do. *)
      | Ops.Int64_prec _ -> ""
      | Ops.Uint64_prec _ -> ""
      | Ops.Void_prec -> ""

    (* MSL's math library has [float] and [half] overloads only, so a math builtin called on an
       integer operand is an ambiguous call (gh-ocannl-1731). An integer precision's math operators
       therefore call the f32 overload: the precision the CUDA and HIP tables already compute
       integer math at ([expf], [sqrtf], ...). cc's C reference calls the double functions, which
       MSL lacks, so a large integer operand can round differently here (and on CUDA/HIP) than on
       cc. Since gh-ocannl-1785 the shared renderer computes a real-valued operator at an integer
       precision through the FLOAT arms itself ([C_syntax]'s [integer_op]), so the real-valued
       integer arms below are reached only by name harvesting. The arms over an integer operand
       ([Trunc], [Satur01], [Relu], [Max], [Min]) are integer-typed (gh-ocannl-1883). *)
    let int_via_f32 fn v = group (string (fn ^ "((float)") ^^ parens v ^^ rparen)

    (* The integer arms the C reference ({!Ops.binop_c_syntax} / {!Ops.unop_c_syntax}) refuses,
       refused here with the same reason rather than rendered into an ambiguous call. *)
    let int_refusal prec what =
      invalid_arg
        (Printf.sprintf "Metal C_syntax_config: %s not supported for integer precisions (got %s)"
           what (Ops.prec_string prec))

    (* MSL's math library has [float] and [half] overloads but no [bfloat] ones, so a builtin called
       on bfloat operands promotes them and returns [float] -- and unlike C, MSL rejects the
       narrowing assignment back to a bfloat destination ("assigning to 'bfloat' from incompatible
       type 'float'"). Every math builtin is affected, so the result is bridged back here rather
       than one operator at a time (gh-ocannl-549).

       The *call* is unambiguous: MSL's [bfloat] is a native scalar type with a single implicit
       conversion, unlike [__nv_bfloat16] / [__hip_bfloat16], whose several conversion operators
       make the call itself ambiguous on the other GPU backends. Conversely those backends accept
       the narrowing assignment (their converting constructor is implicit), which is why the same op
       tables fail there only where the float result becomes the operand of a bfloat16 binop -- i.e.
       only in the placement that inlines it.

       Arithmetic, comparisons, the ternary and the bfloat literal suffix ([0.0bf], used by the
       gates and by [Recip]) are all native for [bfloat] and need no bridging. *)
    let bf16_from_builtin prec doc =
      match prec with Ops.Bfloat16_prec _ -> group (string "(bfloat)" ^^ parens doc) | _ -> doc

    let ternop_syntax prec op =
      match op with
      | Ops.Where ->
          (* A short-circuiting ternary, exactly as on the C/CUDA/HIP backends — NOT [select]: MSL's
             [select] is a function call that evaluates both branches, so a range guard (an inlined
             concatenation's component guards, gh-504's clamped-window guards) would still evaluate
             its guarded out-of-range buffer read. The whole conditional is parenthesized (cf. the
             CUDA rendering's precedence note). *)
          fun v1 v2 v3 -> group (parens (parens v1 ^^ string " ? " ^^ v2 ^^ string " : " ^^ v3))
      | FMA ->
          fun v1 v2 v3 ->
            bf16_from_builtin prec
              (group (string "fma(" ^^ separate comma_sep [ v1; v2; v3 ] ^^ rparen))
      | Mul3 -> fun v1 v2 v3 -> group (parens (v1 ^^ string " * " ^^ v2 ^^ string " * " ^^ v3))

    let select_blend_policy () =
      (Backend_intf.effective_facts Backend_intf.metal_facts).Backend_intf.select_blend_policy

    (* gh-ocannl-2400: when Metal's effective select policy blends, render an admitted value select
       over [auto] locals in a GNU statement expression ([Blend_over_locals { decl = "auto"; wrap =
       `Stmt_expr }], since MSL 3.1 rejects C++ lambda expressions while accepting statement
       expressions). MSL has no [double], so only the native float precisions ([half], [bfloat],
       [float]) blend; [fp8] computes at [single]. *)
    let select_blend_syntax prec =
      if Backend_intf.equal_select_blend_policy (select_blend_policy ()) No_blend then None
      else
        match prec with
        | Ops.Half_prec _ | Ops.Bfloat16_prec _ | Ops.Single_prec _ ->
            Some (C_syntax.Blend_over_locals { decl = "auto"; wrap = `Stmt_expr })
        | _ -> None

    let infix_binop op v1 v2 = parens (infix 2 1 (string op) v1 v2)

    let binop_syntax prec op =
      (* The match stays exhaustive over (op, prec) -- that is what catches a newly added operator
         here -- but arms whose spelling is plain C delegate to {!C_syntax.default_binop_syntax}
         rather than restating the token. *)
      let f = infix_binop in
      let func fn v1 v2 = group (string fn ^^ parens (v1 ^^ comma ^^ space ^^ v2)) in
      (* Math-library calls need the bfloat16 result bridged back; see [bf16_from_builtin]. *)
      let math fn v1 v2 = bf16_from_builtin prec (func fn v1 v2) in
      match (op, prec) with
      | Ops.Add, _ -> f "+"
      | Sub, _ -> f "-"
      | Mul, _ -> f "*"
      | Div, _ -> f "/"
      | ( Mod,
          ( Ops.Byte_prec _ | Ops.Uint16_prec _ | Ops.Int32_prec _ | Ops.Uint32_prec _
          | Ops.Int64_prec _ | Ops.Uint64_prec _ ) ) ->
          f "%"
      (* The fast [fmod] is [x - y * trunc(x / y)]-shaped (gh-ocannl-1684, M4 Max): NaN for a finite
         [x] over an infinite [y], where C returns [x], and [+0] for an exact remainder of a
         negative [x], where C returns [-0]. [precise::fmod] is C's; it has no half overload, so
         half widens (the remainder is exact in half: no rounding back). *)
      | Mod, Ops.Half_prec _ ->
          fun v1 v2 ->
            group
              (string "(half)precise::fmod(" ^^ string "(float)" ^^ parens v1 ^^ comma ^^ space
             ^^ string "(float)" ^^ parens v2 ^^ rparen)
      | Mod, _ -> math "precise::fmod"
      (* [fmax]/[fmin] are float-only and the integer [max]/[min] want one operand type; the
         [Builtins_metal] templates compare in the operands' common type instead (an inlined [uchar]
         sum stays an [int]; a float-valued operand is computed at the float arms,
         gh-ocannl-1785). *)
      | Max, p when Ops.is_integer p -> func "ocannl_max"
      | Min, p when Ops.is_integer p -> func "ocannl_min"
      | Max, _ -> math "fmax"
      | Min, _ -> math "fmin"
      (* Comparisons and logical connectives are spelled the same in MSL as in C, so they render
         through the shared default. The constructors stay listed to keep the match
         exhaustiveness-checked. Converting the resulting C++ [bool] to [prec] at float precisions
         lives centrally in {!C_syntax.C_syntax} via {!truth_conversion} below (gh-ocannl-2891). *)
      | ((Cmpeq | Cmpne | Cmplt | Cmple | And | Or) as op), _ ->
          C_syntax.default_binop_syntax prec op
      | Relu_gate, Ops.Half_prec _ ->
          fun v1 v2 ->
            group
              (parens
                 (group (parens (v1 ^^ string " > 0.0h"))
                 ^^ space ^^ string "?" ^^ space ^^ v2 ^^ space ^^ string ":" ^^ space
                 ^^ string "0.0h"))
      | Relu_gate, Ops.Single_prec _ ->
          fun v1 v2 ->
            group
              (parens
                 (group (parens (v1 ^^ string " > 0.0f"))
                 ^^ space ^^ string "?" ^^ space ^^ v2 ^^ space ^^ string ":" ^^ space
                 ^^ string "0.0f"))
      | Relu_gate, Ops.Double_prec _ ->
          raise @@ Utils.User_error "Metal backend does not support double precision"
      | Relu_gate, _ (* Byte_prec, Void_prec *) ->
          fun v1 v2 ->
            group
              (parens
                 (group (parens (v1 ^^ string " > 0"))
                 ^^ space ^^ string "?" ^^ space ^^ v2 ^^ space ^^ string ":" ^^ space ^^ string "0"
                 ))
      | Satur01_gate, p_res ->
          (* The predicate takes the condition once, while the ternary guards the payload and keeps
             its integer promotions (gh-ocannl-1883). *)
          let zero = if Ops.is_integer p_res then "0" else "0.0" ^ metal_prec_suffix_float p_res in
          fun v1 v2 ->
            group
              (parens
                 (string "ocannl_sat01_open" ^^ parens v1 ^^ space ^^ string "?" ^^ space ^^ v2
                ^^ space ^^ string ":" ^^ space ^^ string zero))
      | ToPowOf, Ops.Half_prec _ ->
          (* Widen both operands and round back once, as CUDA and HIP do (gh-ocannl-1198), so half
             pow is f32 [pow] narrowed under either compile-option math policy (the modern split on
             macOS 15+, the legacy [fastMathEnabled=false] on macOS 14) rather than whatever the
             half overload does there. *)
          fun v1 v2 ->
            group
              (string "(half)pow("
              ^^ separate comma_sep [ string "(float)" ^^ parens v1; string "(float)" ^^ parens v2 ]
              ^^ rparen)
      | ToPowOf, p when Ops.is_integer p -> int_refusal p "ToPowOf"
      | ToPowOf, _ -> math "pow"
      (* The RNG ops call the same builtins under the same precision contract on every C-family
         backend, so they render through the shared helper. *)
      | ((Threefry4x32_crypto | Threefry4x32_light | Uint4x32_to_prec_uniform_lane) as op), _ ->
          C_syntax.rng_binop_syntax ~backend:"Metal" ~call:func prec op
      | Arg1, _ | Arg2, _ -> invalid_arg "Metal C_syntax_config: Arg1/Arg2 not operators"

    (* gh-ocannl-2729, gh-ocannl-2891: in MSL a comparison/logical expression is a C++ [bool], while
       an inlined operand of a builtin with only [float] and [half] overloads ([fmax], [fmin], ...)
       is otherwise an ambiguous call. Integer operands reach the [ocannl_max]/[ocannl_min]
       templates and C's integer promotions; fp8 computes at single; double is unsupported and stays
       the identity without calling [typ_of_prec]. Defined after Metal's [typ_of_prec] override so
       it binds MSL type names rather than [Pure_C_config]'s. *)
    let truth_conversion = function
      | (Ops.Half_prec _ | Ops.Bfloat16_prec _ | Ops.Single_prec _) as prec ->
          ("(" ^ typ_of_prec prec ^ ")", "")
      | _ -> ("", "")

    let unop_syntax prec op =
      let func_doc fn v = group (string fn ^^ parens v) in
      (* Math-library calls need the bfloat16 result bridged back; see [bf16_from_builtin]. *)
      let math_doc fn v = bf16_from_builtin prec (func_doc fn v) in
      (* Half operands widen and round back once, as half [ToPowOf] does (gh-ocannl-1288): a half
         result is the f32 builtin narrowed under whichever compile-option math policy is in force,
         rather than whatever the half overload does under it. Measured on M4 Max over all 65536
         half inputs ([benchmarks/runners/ocannl/metal_half_math_probe.ml]), the overloads already
         matched the widened form bitwise under both policies except [sin(-0)] (the overload drops
         the sign) and, under the modern policy only, [sin]/[cos] of inf and NaN (the overload gives
         NaN, the fast f32 functions 0 -- since gh-ocannl-1435 [ocannl_sin]/[ocannl_cos] guard
         those, see [Builtins_metal]). [Recip_sqrt] and [Tanh_approx] keep their overloads: see the
         backend-precision note. *)
      let widened_math fn =
        match prec with
        | Ops.Half_prec _ ->
            fun v -> group (string ("(half)" ^ fn ^ "((float)") ^^ parens v ^^ rparen)
        | p when Ops.is_integer p -> int_via_f32 fn
        | _ -> math_doc fn
      in
      match (op, prec) with
      | Ops.Identity, _ -> fun v -> v
      | Neg, _ -> fun v -> string "-" ^^ parens v
      | Exp, _ -> widened_math "exp"
      | Log, _ -> widened_math "log"
      | Exp2, _ -> widened_math "exp2"
      | Log2, _ -> widened_math "log2"
      | Sin, _ -> widened_math "ocannl_sin"
      | Cos, _ -> widened_math "ocannl_cos"
      | Sqrt, _ -> widened_math "sqrt"
      | Relu, Ops.Half_prec _ -> fun v -> func_doc "max" (separate comma_sep [ string "0.0h"; v ])
      | Relu, Ops.Single_prec _ -> fun v -> func_doc "max" (separate comma_sep [ string "0.0f"; v ])
      | Relu, Ops.Bfloat16_prec _ ->
          (* Bridged like every other math builtin (see [bf16_from_builtin]), but spelled out
             because the other operand is a literal: an untyped [0] would resolve to the *integer*
             [max] and truncate the activation to an integer — with sub-unit activations that
             silently zeroes the whole forward pass. *)
          fun v -> group (string "(bfloat)max(0.0f, (float)" ^^ parens v ^^ rparen)
      | Relu, Ops.Double_prec _ ->
          raise @@ Utils.User_error "Metal backend does not support double precision"
      (* Through [Builtins_metal]'s [ocannl_max], for [Max]'s reasons: an [int] literal against a
         [uchar], [ushort], [uint] or 64-bit operand makes the integer [max] ambiguous, and casting
         the operand would narrow an integer-promoted sum. *)
      | Relu, p when Ops.is_integer p ->
          fun v -> func_doc "ocannl_max" (separate comma_sep [ string "0"; v ])
      | Relu, _ (* Uint4x32_prec, Void_prec *) ->
          fun v -> func_doc "max" (separate comma_sep [ string "0"; v ])
      | Satur01, Ops.Bfloat16_prec _ ->
          (* Like [Relu], spelled out rather than bridged: [clamp(bfloat, 0.0bf, 1.0bf)] — the
             suffixed form the generic arm below would emit — is itself ambiguous in MSL. *)
          fun v -> group (string "(bfloat)clamp((float)" ^^ parens v ^^ string ", 0.0f, 1.0f)")
      (* Integer-typed, like [Relu] (gh-ocannl-1883): [clamp((float)v, 0.0f, 1.0f)] was a float,
         which [%] does not take. *)
      | Satur01, p when Ops.is_integer p ->
          fun v ->
            func_doc "ocannl_max"
              (separate comma_sep
                 [ string "0"; func_doc "ocannl_min" (separate comma_sep [ string "1"; v ]) ])
      | Satur01, p ->
          let s = metal_prec_suffix_float p in
          fun v ->
            func_doc "clamp" (separate comma_sep [ v; string ("0.0" ^ s); string ("1.0" ^ s) ])
      | Recip, p ->
          let s = metal_prec_suffix_float p in
          fun v -> infix_binop "/" (string @@ "1.0" ^ s) v
      | Recip_sqrt, p when Ops.is_integer p -> int_refusal p "Recip_sqrt"
      | Recip_sqrt, _ -> math_doc "rsqrt"
      (* Reached with an integer operand only, which is its own truncation: the shared renderer
         truncates a float-valued operand at the float arm (gh-ocannl-1785). [trunc((float)v)] was a
         float, which [%] does not take and which rounds an int32 above 2^24 (gh-ocannl-1883). *)
      | Trunc, p when Ops.is_integer p -> parens
      | Trunc, _ -> math_doc "trunc"
      (* gh-ocannl-1435: the fast f32 [tanh] the production policy selects returns 0 for x from
         about 43.7 and NaN from about 44.4 up (+inf included), +0 for -0, flushes |x| < 2^-26 to 0
         and is off by up to 2050 ulps near 2^-12
         (benchmarks/runners/ocannl/metal_f32_math_probe.ml). [precise::tanh] is within 2 ulps of
         f64 everywhere, IEEE on the special values, and bitwise the legacy policy's [tanh]; it
         costs 4x on 1024 back-to-back calls per thread (ALU-bound throughput) and nothing
         measurable on a load-call-store stream. Half and bfloat16 widen exactly to the f32
         overload, then narrow to the destination precision. *)
      | Tanh_approx, (Ops.Half_prec _ | Ops.Bfloat16_prec _) ->
          fun v ->
            group
              (parens (string (typ_of_prec prec))
              ^^ string "precise::tanh((float)" ^^ parens v ^^ rparen)
      | Tanh_approx, _ -> math_doc "precise::tanh"
      (* A floating Not is numeric, so composing two of them under [/] must not divide bools. *)
      | Not, p when Ops.is_float p ->
          fun v -> group (string (typ_of_prec p) ^^ parens (string "!" ^^ parens v))
      | Not, _ -> fun v -> string "!" ^^ v
      | Uint4x32_to_prec_uniform1, _ ->
          fun v -> func_doc ("uint4x32_to_" ^ Ops.prec_string prec ^ "_uniform") v
    (* Logical not *)

    (* Keep vec_unop_syntax same as in pure C syntax. *)

    let constant_literal prec c =
      (* MSL parses floating literals as f32 before the integer cast (gh-ocannl-2084). Truncate on
         the host, then spell the in-range integer result directly. Small integral constants keep
         their floating spelling; the shared 2^53 fold bound stays unchanged. *)
      let integer = Float.round_towards_zero c in
      if
        Ops.integer_constant_converts prec c
        && ((not (Float.is_integer c)) || Float.(abs c > 16777216.))
      then
        if Float.(integer = -9223372036854775808.) then "(-9223372036854775807L - 1L)"
        else
          let suffix =
            match prec with
            | Ops.Uint32_prec _ -> "u"
            | Ops.Int64_prec _ -> "L"
            | Ops.Uint64_prec _ -> "UL"
            | _ -> ""
          in
          Printf.sprintf "%.0f%s" integer suffix
      else constant_literal prec c

    let convert_precision ~from ~to_ =
      match (from, to_) with
      | Ops.Double_prec _, Ops.Double_prec _
      | Ops.Single_prec _, Ops.Single_prec _
      | Ops.Half_prec _, Ops.Half_prec _
      | Ops.Byte_prec _, Ops.Byte_prec _
      | Ops.Uint16_prec _, Ops.Uint16_prec _
      | Ops.Int32_prec _, Ops.Int32_prec _
      | Ops.Uint32_prec _, Ops.Uint32_prec _
      | Ops.Int64_prec _, Ops.Int64_prec _
      | Ops.Uint64_prec _, Ops.Uint64_prec _
      | Ops.Uint4x32_prec _, Ops.Uint4x32_prec _
      | Ops.Bfloat16_prec _, Ops.Bfloat16_prec _
      | Ops.Fp8_prec _, Ops.Fp8_prec _
      | Ops.Void_prec, Ops.Void_prec ->
          ("", "")
      (* Uint4x32 conversions - special handling. A plain conversion out of a block is refused, as
         on every backend (gh-ocannl-1785): this arm used to read it as the uniform conversion. *)
      | Ops.Uint4x32_prec _, _ -> Ops.no_plain_uint4x32_conversion ~to_
      | _, Ops.Uint4x32_prec _ -> (Ops.prec_string from ^ "_to_uint4x32(", ")")
      (* fp8 conversions go through the software codec, which is where the storage/compute seam
         lands for e5m2 on Metal: a load widens once, a store narrows once, and the arithmetic in
         between is f32 ([compute_prec]). The spellings mirror {!Ops.c_convert_precision}'s fp8
         arms, so a tensor written by a C backend reads back identically here. A store casts its
         operand to [float] whatever its precision: an operator computed at f32 can be MSL-typed
         [bool] (a comparison), which [single_to_fp8]'s [float] parameter would narrow implicitly
         (gh-ocannl-1768). *)
      | Ops.Fp8_prec _, (Ops.Single_prec _ | Ops.Double_prec _) -> ("fp8_to_single(", ")")
      | Ops.Fp8_prec _, _ -> ("(" ^ typ_of_prec to_ ^ ")(fp8_to_single(", "))")
      | _, Ops.Fp8_prec _ -> ("single_to_fp8((float)(", "))")
      (* Metal has no native double. Keep double tensor storage unsupported in [typ_of_prec], so a
         declared double buffer/local still fails instead of being silently degraded. This
         conversion case is only for scalar expression casts emitted by the shared lowering;
         currently the guarded dynamic gather uses [double] as a signed guard precision for
         float-precision ids, and Metal renders that scalar guard as [float] (exact only below 2^24
         -- prefer integer-precision ids, e.g. [Nn_blocks.class_ids_of_int_list], whose guard runs
         in native integer comparisons instead). *)
      | _, Ops.Double_prec _ -> ("(float)(", ")")
      (* Default case for all other conversions *)
      | _ -> ("(" ^ typ_of_prec to_ ^ ")(", ")")

    (* [half] and [bfloat] are native MSL scalars and compute where they store; fp8 is not a type at
       all here, so it takes gh-ocannl-517's seam instead — stored as a byte, computed in f32,
       converted once per load and once per store by [convert_precision] above. The same resolution
       [Numerics.cpu_compute_prec] gives fp8 on the CPU backends, and a function of the storage
       precision alone, as the signature requires. *)
    let compute_prec = function Ops.Fp8_prec _ -> Ops.single | prec -> prec

    (* gh-ocannl-663: the ordinary seeded f16 tiles accumulate in fragments of the storage
       precision, so serial and tensorized residency agree; fp8 has no accumulator format and
       computes in f32 above regardless of policy. Restated next to the [compute_prec] override
       because the pair binds at [include] time (signature coupling note).

       Under [Numerics.Fp16_wide], f16 accumulators reside in f32 here and in the tensorized path:
       MSL accepts half operand fragments with an f32 accumulator, while the two MMA lowering hooks
       convert the f16 destination only at their outer load/store boundary (gh-ocannl-837). *)
    let accum_prec prec =
      match prec with
      | Ops.Half_prec _ when Metal_mma.fp16_accum_wide () -> Ops.single
      (* gh-ocannl-838: likewise bf16 where the uniform-bf16 MMA arm swaps to a float accumulator
         over bfloat operands (gh-ocannl-923) -- under [Bf16_wide], and since gh-ocannl-2029 under
         [Bf16_auto] too: the storage-width bfloat fragment narrows once per 8-deep k block, never
         per step like a storage-width serial loop, so only the wide pair agrees
         ([Metal_mma.bf16_accum_wide]). *)
      | Ops.Bfloat16_prec _ when Metal_mma.bf16_accum_wide () -> Ops.single
      | _ -> compute_prec prec

    (* MSL has no [long long]: its 64-bit signed scalar is [long] (what [int64_t] names here), so
       the portable-C default's [(long long)] / [%lld] pair would not compile. [os_log] checks the
       format string against the argument types at shader-compile time, so the width has to be right
       rather than merely wide enough. *)
    let log_index_arg doc =
      if Utils.settings.large_models then ("%ld", PPrint.(string "(long)" ^^ doc)) else ("%d", doc)

    (* Metal spells [uint4x32] as its native [uint4] vector, whose lanes subscript. *)
    let uint4x32_log_lane doc lane = PPrint.(parens doc ^^ brackets (string (Int.to_string lane)))

    (* If we wanted to reintroduce the log_id parameter: [Log_id { param_typ = "const int&";
       param_name = "log_id" }]. *)
    let log_channel = C_syntax.Log_os { object_name = metal_log_object_name }
  end

  let backend_facts = Backend_intf.metal_facts

  let codegen_capabilities () =
    let module Config = C_syntax_config (struct
      let procs = [||]
    end) in
    C_syntax.codegen_capabilities (module Config)

  (* Whether a failed [newLibraryWithSource:] reported a diagnostic the compiler attached to the
     source, as ["program_source:LINE:COL: error: ..."]: the compiler read the generated code and
     rejected it, so the failure is that code's. *)
  let compiler_diagnosed_error msg =
    let prefix = "program_source:" in
    let n = String.length msg in
    let rec digits i = if i < n && Char.is_digit msg.[i] then digits (i + 1) else i in
    let diagnosed_at start =
      let after_line = digits start in
      after_line > start && after_line < n
      && Char.equal msg.[after_line] ':'
      &&
      let after_col = digits (after_line + 1) in
      after_col > after_line + 1
      && String.is_prefix (String.drop_prefix msg after_col) ~prefix:": error:"
    in
    List.exists (String.substr_index_all msg ~may_overlap:false ~pattern:prefix) ~f:(fun i ->
        diagnosed_at (i + String.length prefix))

  (* The compile options of a compile made now, under the current routine-logging setting. *)
  let metal_option_state () = Compiler_options.metal_of_run ~math_api:(runtime_math_api ())

  (* The compile options a link compiles [k] under, computed once per link: what the kernel code
     cache keys on is what [compile_metal_source] applies. The routine-logging part is the one the
     source was rendered under, not the setting at link time. *)
  let kernels_option_state (k : kernels) =
    Compiler_options.metal ~routine_logging:k.routine_logging ~math_api:(runtime_math_api ())

  (* Writes [source] as the [<name>.metal] build artifact when debug files are on: the extension is
     the backend's stated [source_extension] fact, which test-side readers are held equal to. *)
  let write_source_artifact ?suffix ~name source =
    if Utils.settings.output_debug_files_in_build_directory then (
      let metal_file =
        Utils.routine_artifact_path ?suffix ~extension:Backend_intf.metal_facts.source_extension
          name
      in
      Stdio.Out_channel.write_all metal_file ~data:source;
      Some metal_file)
    else None

  (* The [MTLCompileOptions] an option state names. *)
  let metal_compile_options option_state =
    let options = Me.CompileOptions.init () in
    List.iter option_state ~f:(function
      | Compiler_options.Language_version_3_1 ->
          (* Version 3.1 is required for the [bfloat] type (bfloat16 precision). *)
          Me.CompileOptions.set_language_version options
            Me.CompileOptions.LanguageVersion.version_3_1
      | Language_version_3_2 ->
          Me.CompileOptions.set_language_version options
            Me.CompileOptions.LanguageVersion.version_3_2
      | Fast_math_enabled enabled -> Me.CompileOptions.set_fast_math_enabled options enabled
      | Math_mode_safe -> Me.CompileOptions.set_math_mode options Me.CompileOptions.MathMode.Safe
      | Math_functions_fast ->
          Me.CompileOptions.set_math_floating_point_functions options
            Me.CompileOptions.MathFloatingPointFunctions.Fast
      | Enable_logging -> Me.CompileOptions.set_enable_logging options true);
    options

  let%diagn_sexp compile_metal_source ~name ~routine_names ~source ~metal_file ~option_state ~device
      =
    let options = metal_compile_options option_state in
    [%log "metal options", (Compiler_options.render_metal option_state : string)];
    (* The kernels this library compiles, counted where Metal's compiler runs (gh-ocannl-1314):
       [Compile_driver] counted them as rendered only. *)
    Compile_cost.record_kernels ~rendered:0 ~compiled:(List.length routine_names);
    try
      let lib = Me.Library.on_device device ~source options in
      Alloc_census.count_module_loaded ();
      Stdlib.Gc.finalise (fun _ -> Alloc_census.count_module_unloaded ()) lib;
      lib
    with Failure msg ->
      let options_rendered = Compiler_options.render_metal option_state in
      let exn =
        if compiler_diagnosed_error msg && not (C_syntax.missing_include msg) then
          (* The compiler rejected the generated source: a typed decline of this kernel, as the cc
             backend raises at its compiler call and CUDA's [classify_failure] answers for
             [NVRTC_ERROR_COMPILATION] (ahrefs/ocannl#1387). Untyped, it was [Fatal] under
             [strict_failure_classification] and [User_schedule] provenance, so one rejected kernel
             ended a tuner search or the whole isolated per-kernel table. The detail carries the
             compiler's report, not the source: a declined candidate is counted and logged, and
             several of them must not each print a whole kernel. *)
          let source_note =
            match metal_file with
            | Some file -> "the generated .metal file at " ^ file
            | None ->
                "the generated .metal file (rerun with \
                 --ocannl_output_debug_files_in_build_directory=true to write it)"
          in
          Schedule_outcome.Cause_at
            ( Schedule_outcome.Backend_compile,
              Schedule_outcome.Backend_rejected
                {
                  backend = Device_config.name;
                  stage = "compiler";
                  severity = Schedule_outcome.Compiler_bug;
                  detail =
                    Printf.sprintf
                      "OCANNL metal backend: generated code for %s failed to compile.\n\
                       %s\n\
                       metal options: %s\n\
                       Compiler output:\n\
                       %s"
                      name
                      (C_syntax.codegen_bug_claim ~artifact:source_note)
                      options_rendered msg;
                } )
        else if Metal_failure.compiler_service_crash msg then
          (* The compiler service crashed on this library, past Metal's own retries: a decline of
             these kernels, as at pipeline creation ([pipeline_of], gh-ocannl-1436). *)
          Schedule_outcome.Cause_at
            ( Schedule_outcome.Backend_compile,
              Metal_failure.compiler_service_crash_cause ~backend:Device_config.name
                ~request:"the library" ~kernel:name msg )
        else
          (* No compiler diagnostic, or a header the compiler could not open: nothing establishes
             that the failure is this kernel's rather than the environment's (an unavailable
             language version or system header fails every kernel alike), so it keeps propagating
             untyped. *)
          let error_msg =
            Printf.sprintf "Metal compilation failed for %s:\n%s\nmetal options: %s\nSource:\n%s"
              name msg options_rendered source
          in
          Stdio.prerr_endline error_msg;
          Failure error_msg
      in
      (* Metal compiles here, at link time, so the failure never crosses [Compile_driver]'s
         attribution; this is the same check (gh-ocannl-707). Attributed on [msg] alone: the untyped
         [error_msg] embeds the source, where every routine's declaration appears. *)
      let backtrace = Stdlib.Printexc.get_callstack 16 in
      C_syntax.attribute_routine_name_failure ~report:msg ~routine_names exn backtrace

  module Compile = C_syntax.Compile_driver (C_syntax_config)

  let conditional_includes = [ ("simdgroup_load", "#include <metal_simdgroup_matrix>") ]

  (* gh-ocannl-1338: the kernel-name harvest's view of this backend ([tools/vendor_idents.ml]): the
     prelude with the conditional includes ahead of it, compiled for the first device under the
     options a link compiles with. *)
  let routine_name_probe () =
    let module Syntax = C_syntax.C_syntax (C_syntax_config (struct
      let procs = [||]
    end))
    in
    let prelude =
      String.concat ~sep:"\n" (List.map conditional_includes ~f:snd) ^ "\n" ^ metal_includes ()
    in
    let device = (get_device ~ordinal:0).dev in
    let options = metal_compile_options (metal_option_state ()) in
    let compile source =
      match Me.Library.on_device device ~source options with
      | _ -> Ok ()
      | exception Failure msg -> Error msg
    in
    Syntax.routine_name_probe ~prelude ~compile

  (* Metal compiles at link time, when a device is available: the rendering is retained, so the link
     can compile any subset of the kernels (gh-ocannl-1605). [artifact_name] is the name the link's
     [.metal] artifact takes: the kernel's own, or the common prefix of a batch's names -- fissioned
     segments of one routine share the routine name as a prefix, and a fixed name would collide
     across routines. *)
  let render ~batch ~names bindings lowereds =
    (* Whether or not the cache is enabled: a test gated on this flag must then see reuse fail. *)
    Compile_cost.record_reuse_capable ();
    let r =
      Compile.render_batch ~names bindings lowereds ~includes:(metal_includes ())
        ~builtins:Builtins_metal.builtins ~conditional_includes ()
    in
    let n = Array.length r.entries in
    (* Rendered here; compiled where Metal's compiler runs, at link ([compile_metal_source]). *)
    Compile_cost.record_kernels ~rendered:n ~compiled:0;
    let symbols = Array.map r.entries ~f:(fun (_, name, _) -> name) in
    let artifact_name =
      if batch then
        let prefix =
          String.(strip ~drop:(equal_char '_') @@ common_prefix (Array.to_list symbols))
        in
        if String.is_empty prefix then "batch" else prefix
      else symbols.(0)
    in
    let source = r.assemble (List.init n ~f:Fn.id) in
    Backend_intf.record_select_source ~facts:Backend_intf.metal_facts source;
    ( r.entries,
      {
        artifact_name;
        source;
        symbols;
        given_names = names;
        assemble = r.assemble;
        key_text = r.key_text;
        routine_logging = Utils.debug_log_from_routines ();
        resolved = ref None;
      } )

  let compile ~name bindings lowered =
    let entries, kernels = render ~batch:false ~names:[| name |] bindings [| lowered |] in
    let kparams, func_name, launch = entries.(0) in
    { kernels; func_name; kparams; bindings; launch }

  let compile_batch ~names bindings lowereds =
    let entries, batch_kernels = render ~batch:true ~names bindings lowereds in
    let funcs = Array.map entries ~f:(fun (kparams, name, launch) -> (name, kparams, launch)) in
    { batch_kernels; funcs; bindings }

  (* {2 The kernel code cache (gh-ocannl-1605)}

     The other backends' cache (gh-ocannl-1314, gh-ocannl-1529, gh-ocannl-1525), at Metal's link: a
     search candidate re-renders the whole routine and typically changes a handful of its kernels,
     so a link compiles only the kernels no earlier link in this process produced -- its cache
     misses -- as ONE library, and reuses the rest. Unlike the others, a Metal link spends most of
     its time after the library compile, creating each kernel's compute pipeline state (about 0.4 s
     of a 1.8 s [gpt2_mini_train] candidate compile was the library), so what the cache holds is a
     [program]: the library together with the pipelines its kernels' links created. A reused kernel
     skips both.

     A kernel's key is its canonical standalone source ([render_batch]'s [key_text i]: the includes
     and the builtins it uses verbatim, its definition with the names it owns renamed by first
     occurrence and its segment index dropped, [Kernel_code_cache.canonical_kernel]), the complete
     Metal compile option state the link applies ([metal_option_state]: language version, math mode,
     math API, logging) and the device, whose library and pipelines are its own. The reused library
     was compiled from the same kernel text up to that renaming, possibly beside other kernels and
     possibly under another name: the builtins are inline helpers and constants, so a companion
     changes nothing a kernel computes, and the function is looked up by the symbol the cache stored
     with it. A pipeline state depends only on its function and device (no descriptor, no function
     constants), and launch geometry is a dispatch argument: [link_proc] checks the current launch
     against the reused pipeline on every link. A pipeline creation that fails caches nothing.

     Process-local and bounded by [metal_kernel_cache_mib], weighted by the source bytes of each
     compiled library -- a proxy: Metal exposes neither a library's nor a pipeline's size, so it is
     no bound on driver memory. 0 disables it, and so does device debugging, where a GPU capture
     shows a library's source and a reused kernel's would be another routine's text: every link then
     compiles one library of all its kernels, as before. *)
  let kernel_cache_capacity_bytes =
    let suspended =
      lazy
        (match Utils.registered_int ~arg_name:"metal_kernel_cache_mib" with
        | m when m >= 0 -> m * 1024 * 1024
        | m ->
            raise
              (Utils.Invalid_config_value
                 {
                   key = "metal_kernel_cache_mib";
                   value = Int.to_string m;
                   expected = "a non-negative integer (MiB)";
                 }))
    in
    once (fun () -> Lazy.force suspended)

  let kernel_cache : (program * string) Kernel_code_cache.t =
    Kernel_code_cache.create ~capacity_bytes:kernel_cache_capacity_bytes

  (* Held from the cache lookups to the publication of what they missed, so two domains linking the
     same kernels cannot both miss and both compile them. *)
  let kernel_compile_lock = Stdlib.Mutex.create ()

  (* Each device's registry ID, by ordinal, read once: [Me.Device.get_attributes] queries every
     attribute and GPU family to answer it, and every resolve keys on it (gh-ocannl-1675). *)
  let registry_ids =
    once (fun () ->
        Array.map (metal_devices ()) ~f:(fun d -> (Me.Device.get_attributes d).registry_id))

  (* Removes the [<name>.part<k>.metal] artifacts an earlier link of this name left, which are not
     this link's. [.part<k>] is a spelling no routine name takes. *)
  let clear_part_artifacts name =
    if Utils.settings.output_debug_files_in_build_directory then
      let extension = Backend_intf.metal_facts.source_extension in
      let dir = Stdlib.Filename.dirname (Utils.routine_artifact_path ~extension name) in
      let part_prefix = Utils.routine_artifact_name ~suffix:".part" ~extension:"" name in
      try
        Array.iter (Stdlib.Sys.readdir dir) ~f:(fun file ->
            if String.is_prefix file ~prefix:part_prefix && String.is_suffix file ~suffix:extension
            then try Stdlib.Sys.remove (Stdlib.Filename.concat dir file) with Sys_error _ -> ())
      with Sys_error _ -> ()

  (* Every kernel of [k] as a program on [device] and the symbol to look it up by: from the kernel
     code cache where an earlier link produced it, the misses compiled as one library. *)
  let resolve_kernels_afresh (device : device) (k : kernels) =
    let n = Array.length k.symbols in
    let all = List.init n ~f:Fn.id in
    let option_state = kernels_option_state k in
    (* The routine's full source is its [.metal] artifact whatever is compiled: the debug view of
       what codegen emitted (and what tests read) does not depend on what the cache held. *)
    let metal_file = write_source_artifact ~name:k.artifact_name k.source in
    (* One library of [idxs]. Every kernel in batch order is the routine's own source, already
       written; any other subset is written as [<name>.part<k>.metal], under the name its
       diagnostics then carry. *)
    let compile_group ~group ~n_groups idxs =
      let whole = n_groups = 1 && List.equal Int.equal idxs all in
      let name, source, metal_file =
        if whole then (k.artifact_name, k.source, metal_file)
        else
          let suffix = ".part" ^ Int.to_string group in
          let source = k.assemble idxs in
          ( k.artifact_name ^ suffix,
            source,
            write_source_artifact ~suffix ~name:k.artifact_name source )
      in
      let routine_names = List.map idxs ~f:(fun i -> (k.symbols.(i), k.given_names.(i))) in
      let library =
        compile_metal_source ~name ~routine_names ~source ~metal_file ~option_state
          ~device:device.dev
      in
      (new_program library, String.length source)
    in
    if not (Kernel_code_cache.enabled kernel_cache && not (Utils.with_runtime_debug ())) then
      Stdlib.Mutex.protect kernel_compile_lock (fun () ->
          clear_part_artifacts k.artifact_name;
          let program, _ = compile_group ~group:0 ~n_groups:1 all in
          Array.map k.symbols ~f:(fun symbol -> (program, symbol)))
    else
      let registry_id = (registry_ids ()).(device.ordinal) in
      let options =
        [
          Compiler_options.render_metal option_state;
          [%string
            "metal device %{device.ordinal#Int} registry %{Unsigned.ULLong.to_string registry_id}"];
        ]
      in
      let options = Array.create ~len:n options in
      let keys =
        Array.init n ~f:(fun i -> Kernel_code_cache.key ~parts:(options.(i) @ [ k.key_text i ]))
      in
      Kernel_code_cache.resolve kernel_cache ~lock:kernel_compile_lock ~keys ~options
        ~symbols:k.symbols ~always_lock:Utils.settings.output_debug_files_in_build_directory
        ~before_compile:(fun ~n_compiled:_ ~n_groups:_ -> clear_part_artifacts k.artifact_name)
        ~compile_group:(fun ~group ~n_groups _options idxs -> compile_group ~group ~n_groups idxs)
        ()

  (* At most once per code value and device ([resolved_memo]). Counted as a device compile at link
     time whether its kernels were compiled or taken from the cache, as an all-hit compile counts on
     the other backends: what [Context.backend_compiles] counts is the work a relink skips
     (gh-ocannl-1440). *)
  let resolve_kernels (device : device) (k : kernels) =
    match !(k.resolved) with
    | Some (d, resolved) when phys_equal d device.dev -> resolved
    | _ ->
        let resolved = resolve_kernels_afresh device k in
        Utils.count_backend_compile ();
        k.resolved := Some (device.dev, resolved);
        resolved

  (* gh-ocannl-344: from the routine's materialized nodes, assign each distinct pool an index (first
     use order), build the [(pool_index, byte_offset)] slot table (one [uint] pair per node,
     matching the kernel prologue order), and return [index_to_pool] for binding [__pool<i>]. Raises
     if the routine touches more than [metal_max_pools] distinct pools. The returned [CArray] is
     kept alive by the caller so its backing store outlives the buffer copy. *)
  let build_pool_binding (dev : device) (ctx_buffers : ctx_buffers) (tns : Tn.t list) =
    let tbl = Hashtbl.create (module Int) and index_to_pool = ref [] and next = ref 0 in
    let idx_of pool_id =
      match Hashtbl.find tbl pool_id with
      | Some i -> i
      | None ->
          let i = !next in
          Int.incr next;
          Hashtbl.set tbl ~key:pool_id ~data:i;
          index_to_pool := pool_id :: !index_to_pool;
          i
    in
    (* (pool_index, byte_offset) per node, in the slot order the shader prologue indexes. *)
    let pairs =
      List.map tns ~f:(fun tn ->
          let loc = Map.find_exn ctx_buffers tn in
          (idx_of loc.pool_id, loc.offset))
    in
    let max_pools = Option.value_exn (hardware_limits ()).Backend_intf.max_bound_pools in
    if !next > max_pools then
      raise
      @@ Utils.User_error
           (Printf.sprintf
              "Metal_backend: routine needs %d distinct pools, over the metal_max_pools=%d binding \
               budget. Upload or copy absent nodes into one destination context before compiling; \
               otherwise reduce the number of independently allocated pools the routine reads."
              !next max_pools);
    (* The slot-table element width must match the MSL type [C_syntax.pool_slot_msl_typ] declared in
       the shader: 64-bit under [large_models] (offsets may exceed UINT32_MAX once the 4 GB per-pool
       cap is lifted), else 32-bit. [keep] holds the backing [CArray] so it outlives the buffer
       copy. *)
    let slots_buf, keep =
      let make (type a) (elem : a Ctypes.typ) (of_int : int -> a) =
        let vals = List.concat_map pairs ~f:(fun (p, o) -> [ of_int p; of_int o ]) in
        let arr = Ctypes.CArray.of_list elem vals in
        let buf =
          Me.Buffer.on_device_with_bytes dev.dev
            ~bytes:Ctypes.(to_voidp (CArray.start arr))
            ~length:(List.length vals * Ctypes.sizeof elem)
            shared_resource_options
        in
        (buf, fun () -> ignore (Sys.opaque_identity arr))
      in
      if C_syntax.pool_slot_is_64 () then make Ctypes.ullong Unsigned.ULLong.of_int
      else make Ctypes.uint Unsigned.UInt.of_int
    in
    (Array.of_list (List.rev !index_to_pool), slots_buf, keep)

  (* Metal command buffers on one queue may begin executing while earlier ones are still running
     (untracked resources), and a routine's task only waits for the input events captured at link
     time — so back-to-back runs of one routine (e.g. training steps that read the loss only once
     per epoch, via [Train.grad_update ?accum_loss]) would race with themselves. Encode a wait for
     the latest all-work signal into the launch's own command buffer: every routine run is followed
     by an [all_work] signal ([Raise_backend.sync_routine]), so this orders the launch after all
     previously enqueued routine work at no extra command buffer — the FIFO-execution semantics CUDA
     streams have natively. No-op on a fresh queue: [all_work] signals [counter + 1] and stores it,
     so the latest signaled value is the current counter, and counter = 1 means no signal was issued
     yet. The wait has to be encoded BEFORE the compute pass, which is where the call below sits:
     [encodeWaitForEvent] orders only what follows it in the buffer, and a wait appended after an
     encoded kernel orders nothing (the shape gh-ocannl-828's probe measured overlapping,
     gh-ocannl-909). Executed pin: [test/operations/back_to_back_runs.ml], a self-incrementing
     routine run back-to-back with no host sync must count every run. *)
  let encode_wait_for_enqueued dev command_buffer =
    let counter = dev.runner.counter in
    if Unsigned.ULLong.compare counter Unsigned.ULLong.one > 0 then
      Me.CommandBuffer.encode_wait_for_event command_buffer
        (Me.SharedEvent.super dev.runner.event)
        counter

  (* Post-link validation (gh-ocannl-536 landing step 3, the portable half): the pre-compile
     [Schedule.check_hardware_limits] judges the schedule against DEVICE-wide limits, but the
     compiled pipeline can be stricter — [maxTotalThreadsPerThreadgroup] drops below the device
     width under register pressure — and knows its own threadgroup-memory footprint. These are typed
     [Resource_exceeded] causes rather than a bare [Utils.User_error]: to a tuner candidate they are
     an ordinary decline (and their key is what the blocker census tabulates), while a hand-written
     schedule still gets the same [Utils.User_error] rendering at the public [Context.compile]
     boundary. Untyped, strict classification would make them fatal and one register-heavy candidate
     would end the search. *)
  let reject_link resource ~requested ~limit detail =
    raise
    @@ Schedule_outcome.Cause_at
         ( Schedule_outcome.Backend_link,
           Schedule_outcome.Resource_exceeded { resource; requested; limit = Some limit; detail } )

  (* The function and compute pipeline state of the kernel [program] holds under [symbol], created
     on its first use and kept with the program, so every later link of the kernel -- this code
     value's or, through the kernel code cache, another's -- reuses them (gh-ocannl-1605).
     [func_name] is the kernel's current name, for diagnostics. A creation that fails keeps
     nothing. *)
  let pipeline_of (program : program) ~metal_device ~func_name symbol =
    Stdlib.Mutex.protect program.pipelines_lock (fun () ->
        match Hashtbl.find program.pipelines symbol with
        | Some func_and_pso -> func_and_pso
        | None ->
            Compile_cost.time_pipeline @@ fun () ->
            let func = Me.Library.new_function_with_name program.library symbol in
            (* Over-limit threadgroup memory never reaches a pipeline to query: Metal refuses to
               create one, and the binding reports it as a bare [Failure] carrying the driver's
               sentence. It is typed here, at the same cause as [link_proc]'s post-link check, with
               the driver's own byte counts (gh-ocannl-1226): the driver applies per-allocation
               alignment the schedule-level estimate does not (each [threadgroup] array is rounded
               up to 4 bytes, so two odd-length [half] tiles summing exactly to the limit are
               refused), so an estimate at the limit can still be over it here. A compiler service
               that crashed on the kernel, past Metal's own retries, is a typed decline of it
               ([Metal_failure.compiler_service_crash], gh-ocannl-1436). Any other pipeline-creation
               failure keeps propagating untyped: nothing here establishes that it is the
               candidate's rather than the environment's. *)
            let pso, _ =
              try Me.ComputePipelineState.on_device_with_function metal_device func
              with Failure msg as exn -> (
                let backtrace = Stdlib.Printexc.get_raw_backtrace () in
                match Metal_failure.classify_pipeline_failure msg with
                | Threadgroup_overflow { requested; limit } ->
                    reject_link Schedule_outcome.Workgroup_memory ~requested ~limit
                      [%string
                        "Metal: pipeline creation for %{func_name} refused its threadgroup memory: \
                         %{requested#Int} bytes requested, over the device limit of %{limit#Int} \
                         bytes (driver: %{msg})"]
                | Compiler_service_crash ->
                    raise
                    @@ Schedule_outcome.Cause_at
                         ( Schedule_outcome.Backend_link,
                           Metal_failure.compiler_service_crash_cause ~backend:Device_config.name
                             ~request:"the pipeline" ~kernel:func_name msg )
                | Unrecognized -> Stdlib.Printexc.raise_with_backtrace exn backtrace)
            in
            Compile_cost.record_pipeline_created ();
            Hashtbl.set program.pipelines ~key:symbol ~data:(func, pso);
            (func, pso))

  let%debug4_sexp link_proc ~prior_context ~(program : program) ~symbol ~func_name
      ~(kparams : (string * kparam_source) list) ~(launch : Low_level.launch_dims) ~lowered_bindings
      ~(ctx_buffers : ctx_buffers) : Task.t =
    let dev = prior_context.device in
    let metal_device = dev.dev in
    let queue = dev.runner.queue in
    let runner_label = get_name dev in
    let _func, pso = pipeline_of program ~metal_device ~func_name symbol in
    let block_product = Low_level.launch_block_threads launch in
    let max_threads = Me.ComputePipelineState.get_max_total_threads_per_threadgroup pso in
    if block_product > max_threads then
      reject_link Schedule_outcome.Workgroup_threads ~requested:block_product ~limit:max_threads
        [%string
          "Metal: threadgroup size %{block_product#Int} for %{func_name} exceeds \
           maxTotalThreadsPerThreadgroup %{max_threads#Int}"];
    (* The compiled kernel's own static threadgroup allocation, which the schedule-level accounting
       (a sum over the staged tnodes) only approximates. A backstop, not the primary check: a kernel
       whose allocation is over the device limit never gets here, because pipeline creation
       ([pipeline_of]) already refused it (gh-ocannl-1226). What remains is a pipeline the driver
       accepted yet reports as over the limit the schedule layer used. The same figure goes to the
       routine's [Compiled_kernels] census, which relates it to that accounting (gh-ocannl-1530). *)
    let static_bytes = Me.ComputePipelineState.get_static_threadgroup_memory_length pso in
    Compiled_kernels.record ~kernel:func_name ~static_workgroup_bytes:static_bytes;
    Option.iter (hardware_limits ()).Backend_intf.max_workgroup_memory_bytes ~f:(fun max_bytes ->
        if static_bytes > max_bytes then
          reject_link Schedule_outcome.Workgroup_memory ~requested:static_bytes ~limit:max_bytes
            [%string
              "Metal: compiled kernel %{func_name} statically allocates %{static_bytes#Int} bytes \
               of threadgroup memory, exceeding the device limit of %{max_bytes#Int} bytes"]);
    (* Precompute the pool-index assignment + slot table once (addresses/offsets are stable after
       allocation). [Some (index_to_pool, slots_buf, arr)] iff this routine uses the pooled
       params. *)
    let pool_binding =
      List.find_map kparams ~f:(function _, Kparam_pool_slots tns -> Some tns | _ -> None)
      |> Option.map ~f:(build_pool_binding dev ctx_buffers)
    in

    let work () : unit =
      [%log3_result "Launching", func_name, "on", runner_label];
      (* Unlike CUDA, we don't use Utils.add_log_processor here. Logs are captured C-side by the
         buffered LogState handler installed on the CommandQueue, and [await] drains them to
         [Utils.log_debug_routine_logs]. *)
      try
        (* Inside a [sequence_segments] batch, encode into the routine's open serial compute pass
           (one command buffer for all segments); standalone, commit our own command buffer. *)
        let fused = dev.runner.fused in
        let command_buffer, encoder =
          match fused with
          | Some (cb, enc) -> (cb, enc)
          | None ->
              raise_on_failure dev.runner;
              let cb = Me.CommandBuffer.on_queue queue in
              encode_wait_for_enqueued dev cb;
              (cb, Me.ComputeCommandEncoder.on_buffer cb)
        in
        Me.ComputeCommandEncoder.set_compute_pipeline_state encoder pso;

        (* Set arguments *)
        List.iteri kparams ~f:(fun index (_p_name, p_source) ->
            match p_source with
            | Kparam_ptr tn when Map.mem ctx_buffers tn ->
                (* gh-ocannl-344: the tnode is a region of a (possibly multi-tenant) pool slab; bind
                   the slab buffer at the tnode's byte offset so the kernel pointer parameter points
                   at this tnode, not the pool base. *)
                let loc = Map.find_exn ctx_buffers tn in
                Me.ComputeCommandEncoder.set_buffer encoder ~offset:loc.offset ~index
                  (Slab.resolve_pool dev loc)
            | Kparam_ptr tn ->
                (* After gh-ocannl-333 there is no host array to wrap as a constant buffer: every
                   in-context node (including constants) is allocated in [ctx_buffers] by the
                   allocator, which uploads any host initialization data there. *)
                failwith
                  (Stdlib.Format.asprintf "Kparam_ptr %a not found in ctx_buffers for %s"
                     Tn.Debug_name.pp (Tn.debug_name tn) func_name)
            | Kparam_serial_scratch _ -> invalid_arg "Metal_backend.link: CUDA scratch parameter"
            | Kparam_pool_slab i ->
                (* Bind pool param [i] to the slab assigned index [i]; the unused tail (i >= number
                   of distinct pools) duplicates pool 0 so the shader's local pool array is fully
                   bound without extra bindings. Pools are bound at offset 0 -- the per-node byte
                   offset is applied in-shader via the slot table. *)
                let index_to_pool, _, _ = Option.value_exn ~here:[%here] pool_binding in
                let pool_id =
                  if i < Array.length index_to_pool then index_to_pool.(i) else index_to_pool.(0)
                in
                Me.ComputeCommandEncoder.set_buffer encoder ~index
                  (Slab.resolve_pool dev { pool_id; offset = 0 })
            | Kparam_pool_slots _ ->
                let _, slots_buf, _ = Option.value_exn ~here:[%here] pool_binding in
                Me.ComputeCommandEncoder.set_buffer encoder ~index slots_buf
            | Static_idx s ->
                let value = !(Indexing.find_exn lowered_bindings s) in
                (* Bind-time validation (docs/design/signed-index-precision.md), mirroring the CUDA
                   backend's launch-side checks. *)
                Indexing.validate_bound_value ~width64:Utils.settings.large_models s value;
                let size = Ctypes.sizeof Ctypes.int in
                let bytes_ptr = Ctypes.(allocate int value |> to_voidp) in
                Me.ComputeCommandEncoder.set_bytes encoder ~bytes:bytes_ptr ~length:size ~index
            | Merge_buffer -> (
                match !(dev.merge_buffer) with
                | Some loc ->
                    Me.ComputeCommandEncoder.set_buffer encoder ~offset:loc.offset ~index
                      (Slab.resolve_pool dev loc)
                | None -> failwith [%string "Merge_buffer requested but not set for %{func_name}"])
            | Log_file_name ->
                (* TODO:We could tag logs with a run id. *)
                assert false);

        (* Launch dimensions derived from hardware-annotated loops (axis-types proposal §4);
           all-Serial kernels dispatch one threadgroup of one thread, as before. *)
        Me.ComputeCommandEncoder.dispatch_threadgroups encoder
          ~threadgroups_per_grid:
            { width = launch.grid.(0); height = launch.grid.(1); depth = launch.grid.(2) }
          ~threads_per_threadgroup:
            { width = launch.block.(0); height = launch.block.(1); depth = launch.block.(2) };

        match fused with
        | Some _ -> () (* [sequence_segments] ends the pass and commits once, after all segments. *)
        | None ->
            Me.ComputeCommandEncoder.end_encoding encoder;
            ignore
              (commit_tracked ~runs_kernels:true dev.runner ~what:("kernel " ^ func_name)
                 command_buffer
                : int)
        (* Make execution synchronous for debugging/simplicity, remove later *)
        (* Me.CommandBuffer.wait_until_completed command_buffer; *)
      with exn ->
        [%log "Exception during kernel launch:", (func_name : string), (exn : exn)];
        (* Raise after logging *)
        raise exn
    in
    Task.Task
      {
        context_lifetime = (program, pso, ctx_buffers, pool_binding);
        (* Keep the library, the PSO and the slot-table buffer alive *)
        description = "launches " ^ func_name ^ " on " ^ runner_label;
        work;
      }

  let link prior_context (code : code) ctx_buffers =
    let program, symbol = (resolve_kernels prior_context.device code.kernels).(0) in
    let lowered_bindings : Indexing.lowered_bindings =
      List.map (Indexing.bound_symbols code.bindings) ~f:(fun s ->
          (s, Indexing.fresh_launch_param ()))
    in
    let task =
      link_proc ~prior_context ~program ~symbol ~func_name:code.func_name ~kparams:code.kparams
        ~launch:code.launch ~lowered_bindings ~ctx_buffers
    in
    (lowered_bindings, task)

  let link_batch prior_context code_batch ctx_buffers =
    let resolved = resolve_kernels prior_context.device code_batch.batch_kernels in
    let lowered_bindings : Indexing.lowered_bindings =
      List.map (Indexing.bound_symbols code_batch.bindings) ~f:(fun s ->
          (s, Indexing.fresh_launch_param ()))
    in
    let count = Array.length code_batch.funcs in
    let tasks =
      Array.mapi code_batch.funcs ~f:(fun index (func_name, kparams, launch) ->
          Resource_fault_injection.hit
            ~artifact:(Routine_segment { routine = func_name; index; count })
            Link_batch_before_segment;
          let program, symbol = resolved.(index) in
          link_proc ~prior_context ~program ~symbol ~func_name ~kparams ~launch ~lowered_bindings
            ~ctx_buffers)
    in
    (lowered_bindings, tasks)

  (* One command buffer for a fissioned routine's whole segment batch: a [Serial]-dispatch compute
     pass executes its dispatches in encoding order — MTLDispatchType.serial semantics, independent
     of resource hazard tracking — which is exactly the grid-wide synchronization each fission
     boundary needs. This replaces per-segment command buffers plus two event command buffers per
     boundary (the dominant per-step cost of fissioned training steps; each command buffer costs
     ~0.2-0.5 ms of pipeline latency). The tasks are this backend's [link_batch] kernel launches:
     while [runner.fused] is set, [link_proc]'s work encodes into the open pass instead of
     committing its own buffer. *)
  let sequence_segments (context : context) ~name ~bindings:_ ~uses_merge_buffer:_
      (tasks : Task.t list) : (Task.t * (unit -> unit)) option =
    let dev = context.device in
    let segments = "fused segments of " ^ name in
    (* The command buffer is built afresh every run, so nothing outlives a run to release. *)
    Some
      ( Task.Task
          {
            context_lifetime = tasks;
            description = segments ^ " on " ^ get_name dev;
            work =
              (fun () ->
                raise_on_failure dev.runner;
                let command_buffer = Me.CommandBuffer.on_queue dev.runner.queue in
                encode_wait_for_enqueued dev command_buffer;
                let encoder =
                  Me.ComputeCommandEncoder.on_buffer_with_dispatch_type command_buffer
                    Me.ComputeCommandEncoder.DispatchType.Serial
                in
                dev.runner.fused <- Some (command_buffer, encoder);
                Exn.protect
                  ~f:(fun () -> List.iter tasks ~f:Task.run)
                  ~finally:(fun () ->
                    dev.runner.fused <- None;
                    Me.ComputeCommandEncoder.end_encoding encoder;
                    ignore
                      (commit_tracked ~runs_kernels:true dev.runner ~what:segments command_buffer
                        : int)));
          },
        fun () -> () )
end

(* gh-ocannl-1828: the Metal Toolchain's compiler, [xcrun -sdk macosx metal], as its [--version]
   line ([Apple metal version 32023.922 (metalfe-32023.922.4)]), or [absent]. The backend never runs
   it -- it compiles through [newLibraryWithSource:] -- but a test re-compiling a run's [.metal]
   artifact to AIR does ([branchless_select]'s census), and it is a separate Xcode component:
   whether it is installed, and which version, moves without any file dune sees. *)
let metal_toolchain () =
  let log = Stdlib.Filename.temp_file "ocannl_metal_toolchain_" ".log" in
  let rc =
    Stdlib.Sys.command
      ("xcrun -sdk macosx metal --version > " ^ Stdlib.Filename.quote log ^ " 2>&1 < /dev/null")
  in
  let first = try List.hd (Stdio.In_channel.read_lines log) with Sys_error _ -> None in
  (try Stdlib.Sys.remove log with Sys_error _ -> ());
  match first with
  | Some line when rc = 0 && String.is_prefix line ~prefix:"Apple metal version " ->
      String.strip line
  | _ -> "absent"

external product_build_version : string -> string option = "ocannl_metal_product_build_version"

(* A macOS update can change the bundled driver while preserving the math API. *)
let metal_driver_build system_version_plist =
  match Stdio.In_channel.read_all system_version_plist with
  | contents ->
      Option.bind (product_build_version contents) ~f:(fun build ->
          let build = String.strip build in
          Option.some_if (not (String.is_empty build)) ("metal_driver_build", build))
  | exception Stdlib.Sys_error _ -> None

(* gh-ocannl-1038: [Impl.runtime_math_api] shares the runtime query that selects Metal's compile
   options. An OS update can change that answer. The toolchain version identifies the compiler an
   AIR census uses to recompile a run's artifact. Both are available without opening a device. *)
let host_capabilities_from ~system_version_plist =
  [
    ("metal_math_api", Compiler_options.metal_math_api_name (Metal_math_api_runtime.get ()));
    ("metal_toolchain", metal_toolchain ());
  ]
  @ Option.to_list (metal_driver_build system_version_plist)

let host_capabilities () =
  host_capabilities_from ~system_version_plist:"/System/Library/CoreServices/SystemVersion.plist"
