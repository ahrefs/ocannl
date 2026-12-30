open Base

type policy = {
  recording : (unit -> unit) -> unit;
  instantiating : 'a. (unit -> 'a) -> 'a;
  after_launch : unit -> unit;
  before_drop : unit -> unit;
}

type counts = { live : int; created : int; destroyed : int; launch_drops : int }

module Make
    (B : Cuda_like_driver.Backend)
    (Slab : sig
      val resolve_pool : B.device -> Backend_intf.buffer_loc -> B.Driver.Deviceptr.t
      val set_on_invalidate_merge_slab : (B.device -> unit) -> unit
    end) =
struct
  open Backend_intf
  module Driver = B.Driver
  module Weak_registry = Backend_impl.Weak_registry

  let is_driver_error exn = Option.is_some (Driver.error_of_exn exn)

  (* gh-ocannl-1445: a graph-captured routine's instantiated graphs, by capture key, in FIFO order
     for eviction. Destroyed when each release unit of the routine's context is released
     ([destroy_graphs], one of its [routine_releases]) and at process exit, before the device's
     stream, not only on eviction: a cached exec otherwise lived as long as its routine's task, and
     to the end of the process for a routine nobody dropped, and an undestroyed [hipGraphExec] at
     exit is what kept ROCr's [SharedSignalPool] leak report coming back with graph capture on
     (gh-ocannl-1370). *)
  type graph_cache = {
    graphs_device : B.device;
    routine_name : string;
    uses_merge_buffer : bool;
    cache : (string, Driver.Graph.exec) Hashtbl.t;
    order : string Queue.t;
    mutable undestroyed : (string * Driver.Graph.exec) list;
        (** Execs whose destruction raised, with their capture keys, awaiting the next
            [destroy_graphs] (gh-ocannl-2727). Never replayed, and apart from [cache]: a sibling
            upload fork can recapture the same key while the destruction is in flight, and the
            replacement must not shadow the failed exec. *)
    lock : Stdlib.Mutex.t;
        (** Held by every run of the routine and by [destroy_graphs]: upload forks share their
            context's release hooks and can be released from different domains. *)
  }

  let graph_caches : graph_cache Weak_registry.t = Weak_registry.create ()
  let execs_created = Atomic.make 0
  let execs_destroyed = Atomic.make 0
  let launch_drops = Atomic.make 0

  let counts () =
    {
      live =
        List.sum
          (module Int)
          (Weak_registry.live graph_caches)
          ~f:(fun g ->
            Stdlib.Mutex.protect g.lock (fun () ->
                Hashtbl.length g.cache + List.length g.undestroyed));
      created = Atomic.get execs_created;
      destroyed = Atomic.get execs_destroyed;
      launch_drops = Atomic.get launch_drops;
    }

  let artifact ~(device : B.device) ~routine ~key =
    Resource_fault_injection.Graph_capture { device_id = device.device_id; routine; key = Some key }

  (* Idempotent, and the routine stays runnable: its next run captures afresh. The stream is
     synchronized first, since a cached exec may still have a launch pending on it; the cache and
     [g.undestroyed] are emptied under its lock, and every exec taken out of them is attempted
     outside it, with any exec whose destruction raised moved to [g.undestroyed] so a retry release
     destroys it without double-destroying already-freed handles, and the first failure re-raised.
     Not back into [g.cache] (gh-ocannl-2727): a run on a sibling upload fork can capture under the
     same key meanwhile. *)
  let destroy_graphs g =
    let execs =
      Stdlib.Mutex.protect g.lock (fun () ->
          if Hashtbl.is_empty g.cache && List.is_empty g.undestroyed then []
          else (
            B.set_current g.graphs_device.dev;
            Driver.Stream.synchronize g.graphs_device.runner;
            let execs = g.undestroyed @ Hashtbl.to_alist g.cache in
            Hashtbl.clear g.cache;
            Queue.clear g.order;
            g.undestroyed <- [];
            execs))
    in
    let failed = ref [] in
    let destroy_one (key, exec) () =
      try
        Resource_fault_injection.hit
          ~artifact:(artifact ~device:g.graphs_device ~routine:g.routine_name ~key)
          Graph_exec_before_destroy;
        Driver.Graph.exec_destroy exec;
        Atomic.incr execs_destroyed
      with exn ->
        let bt = Stdlib.Printexc.get_raw_backtrace () in
        failed := (key, exec) :: !failed;
        Stdlib.Printexc.raise_with_backtrace exn bt
    in
    Exn.protect
      ~f:(fun () -> Backend_impl.attempt_each (List.map execs ~f:destroy_one))
      ~finally:(fun () ->
        if not (List.is_empty !failed) then
          Stdlib.Mutex.protect g.lock (fun () -> g.undestroyed <- g.undestroyed @ List.rev !failed))

  (* One destruction for each of the device's caches still alive. *)
  let cache_teardowns ?(f = fun _ -> true) device =
    Weak_registry.live graph_caches
    |> List.filter ~f:(fun g -> phys_equal g.graphs_device device && f g)
    |> List.map ~f:(fun g () -> destroy_graphs g)

  let () =
    Slab.set_on_invalidate_merge_slab (fun device ->
        cache_teardowns device ~f:(fun g -> g.uses_merge_buffer) |> Backend_impl.attempt_each)

  let exit_teardown_resource ~after_stream (device : B.device) : Utils.exit_teardown_resource =
    {
      what = [%string "the %{B.display_name} stream of device %{device.ordinal#Int}"];
      is_idle =
        (fun () ->
          B.set_current device.dev;
          Driver.Stream.is_ready device.runner);
      teardown =
        (fun () ->
          (* gh-ocannl-1445, gh-ocannl-3073, gh-ocannl-3100: the cached graphs first, then any exec
             that outlives its cache or never reached one: a launch retains its exec past the
             cache's collection, and the template's destruction can raise before caching. The
             bindings' [Gc.finalise] keeps an exec reachable until its finalizer has run, so the
             device's weak registry cannot lose one that is not yet destroyed, and [exec_destroy] is
             a no-op for those already destroyed. *)
          Exn.protect
            ~f:(fun () ->
              let caches = cache_teardowns device in
              let execs =
                Weak_registry.live (B.graph_execs device.dev)
                |> List.map ~f:(fun exec () ->
                    B.set_current device.dev;
                    Driver.Graph.exec_destroy exec)
              in
              Backend_impl.attempt_each (caches @ execs))
            ~finally:(fun () ->
              Driver.Stream.destroy device.runner;
              after_stream device));
    }

  let max_cached_graphs = 128

  (* One graph for a fissioned routine's whole segment batch (gh-ocannl-488): stream-capture the
     segment launch loop once per distinct set of launch-time-varying arguments — static-index
     binding values, plus the merge-buffer position when the routine reads it — instantiate, and
     replay with a single graph launch per step instead of one kernel launch per segment. Baking
     kernel arguments into the graph is sound because context buffer bases are pre-resolved at link
     time (tnode pools are never reallocated in place while their routines are live; the merge pool,
     which can be, is part of the key by pointer identity) and every other varying argument is part
     of the key. The same-stream linear dependency chain the capture records is exactly the FIFO
     ordering the per-segment launch loop relies on. Instantiated graphs are retained in a bounded
     FIFO cache, so a training loop cycling through batch-index bindings replays cached graphs from
     the second epoch on. Transparent fallback to per-segment launches: when kernel logging is on
     (the log id is a fresh kernel argument every run), when disabled via [gpu_graph_capture=false],
     or permanently for this routine if the driver rejects capture. *)
  let sequence_segments (device : B.device) ~stream_name ~name
      ~(bindings : Indexing.lowered_bindings) ~uses_merge_buffer ~policy (tasks : Task.t list) :
      (Task.t * (unit -> unit)) option =
    let use_capture = List.length tasks > 1 && Cuda_like_config.graph_capture_enabled () in
    if not use_capture then None
    else
      let graphs =
        {
          graphs_device = device;
          routine_name = name;
          uses_merge_buffer;
          cache = Hashtbl.create (module String);
          order = Queue.create ();
          undestroyed = [];
          lock = Stdlib.Mutex.create ();
        }
      in
      Weak_registry.register graph_caches graphs;
      let cache = graphs.cache and order = graphs.order in
      let broken = ref false in
      let run_plain () = List.iter tasks ~f:Task.run in
      let current_key () =
        let idx = List.map bindings ~f:(fun (_, r) -> Int.to_string !r) in
        let merge =
          if not uses_merge_buffer then []
          else
            match !(device.merge_buffer) with
            | Some loc ->
                [
                  Driver.Deviceptr.string_of (Slab.resolve_pool device loc);
                  Int.to_string loc.offset;
                ]
            | None -> [ "no-merge" ]
        in
        String.concat ~sep:";" (idx @ merge)
      in
      let drop_exec_and_run_plain ~key ~message exec =
        Atomic.incr launch_drops;
        Stdio.eprintf
          "%s: launching the graph of %s was refused device memory (%s): dropping its exec and \
           running its segments plainly this time (gh-ocannl-1872)\n\
           %!"
          B.name name message;
        policy.before_drop ();
        Hashtbl.remove cache key;
        Queue.filter_inplace order ~f:(fun k -> not (String.equal k key));
        Driver.Stream.synchronize device.runner;
        Driver.Graph.exec_destroy exec;
        Atomic.incr execs_destroyed;
        run_plain ()
      in
      (* A graph launch refused device memory is NEVER retried on its exec (gh-ocannl-1872).
         Measured on CUDA under a neighbour's hold: after a refused [cuGraphLaunch] of a cached
         exec, the retry was accepted although the memory was still held, and the replay then
         faulted ([CUDA_ERROR_LAUNCH_FAILED], sticky): the driver relaunched without regrowing the
         kernels' local memory. HIP is held to the same shape. The exec is dropped and destroyed,
         the segments run plainly this time -- where each kernel launch backs off correctly, and a
         lasting refusal surfaces as its own -- and the next run captures afresh. Called under
         [graphs.lock]. *)
      let launch_graph ~key exec =
        match
          Resource_fault_injection.hit
            ~artifact:(artifact ~device ~routine:name ~key)
            Graph_capture_replay;
          Driver.Graph.launch exec device.runner
        with
        | () -> policy.after_launch ()
        | exception Resource_fault_injection.Simulated_graph_replay_oom message ->
            drop_exec_and_run_plain ~key ~message exec
        | exception exn -> (
            let backtrace = Stdlib.Printexc.get_raw_backtrace () in
            match Driver.error_of_exn exn with
            | Some { message; out_of_memory = true; _ } ->
                drop_exec_and_run_plain ~key ~message exec
            | _ -> Stdlib.Printexc.raise_with_backtrace exn backtrace)
      in
      let capture ~key =
        let artifact = artifact ~device ~routine:name ~key in
        (* RELAXED, not THREAD_LOCAL: GC finalizers (module unloads, buffer frees of dead handles)
           can fire at any allocation point on the capturing thread, and stricter modes make the
           driver reject such "potentially unsafe" calls mid-capture — with the exception then
           escaping [Gc.finalise] at an arbitrary program point. The finalizers only release dead
           handles, so they are genuinely safe to run concurrently with capture. *)
        Resource_fault_injection.hit ~artifact Graph_capture_begin;
        Driver.Graph.begin_capture ~mode:RELAXED device.runner;
        let graph =
          try
            policy.recording (fun () ->
                Resource_fault_injection.hit ~artifact Graph_capture_launch;
                run_plain ());
            Resource_fault_injection.hit ~artifact Graph_capture_end;
            Driver.Graph.end_capture device.runner
          with exn ->
            (* Terminate the capture before propagating, else the stream stays in capture mode. *)
            (try Driver.Graph.destroy (Driver.Graph.end_capture device.runner)
             with cleanup when is_driver_error cleanup -> ());
            raise exn
        in
        (* Instantiation is where a graph's kernels first reserve their local memory on CUDA, so it
           gets the launches' back-off. The exec is counted and registered at once: the template's
           destruction in [finally] can raise (e.g. [Sys.Break]), which must not orphan an exec
           outside the device's registry (gh-ocannl-3073). *)
        Exn.protect
          ~f:(fun () ->
            Resource_fault_injection.hit ~artifact Graph_capture_instantiate;
            policy.instantiating (fun () ->
                let exec = Driver.Graph.instantiate graph in
                Atomic.incr execs_created;
                Weak_registry.register (B.graph_execs device.dev) exec;
                exec))
          ~finally:(fun () -> Driver.Graph.destroy graph)
      in
      let evict_oldest () =
        let victim = Queue.dequeue_exn order in
        (* The evicted exec may still have a pending launch on the stream. *)
        Driver.Stream.synchronize device.runner;
        Driver.Graph.exec_destroy (Hashtbl.find_exn cache victim);
        Atomic.incr execs_destroyed;
        Hashtbl.remove cache victim
      in
      (* E.g. capture unsupported on this driver: fall back to per-segment launches for this routine
         (same-stream FIFO supplies the segment ordering), and re-run outside capture so a genuine
         launch failure surfaces on the plain path. *)
      let disable_and_run_plain reason =
        broken := true;
        Stdio.eprintf "ocannl: disabling %s graph capture for routine %s (%s)\n%!" B.display_name
          name reason;
        run_plain ()
      in
      let work () =
        if !broken then run_plain ()
        else
          Stdlib.Mutex.protect graphs.lock (fun () ->
              B.set_current device.dev;
              let key = current_key () in
              match Hashtbl.find cache key with
              | Some exec -> launch_graph ~key exec
              | None -> (
                  (* The handlers below cover the capture alone. One that covered the launch too
                     would submit the segments again after a failure past the submission. *)
                  match capture ~key with
                  | exec ->
                      if Queue.length order >= max_cached_graphs then evict_oldest ();
                      Hashtbl.set cache ~key ~data:exec;
                      Queue.enqueue order key;
                      launch_graph ~key exec
                  | exception Resource_fault_injection.Simulated_capture_error reason ->
                      disable_and_run_plain reason
                  | exception exn -> (
                      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
                      match Driver.error_of_exn exn with
                      | Some { message; out_of_memory = true; _ } ->
                          (* Refused device memory after the back-off, which says nothing about
                             capture: run the segments plainly this time, where a lasting refusal
                             surfaces as the kernel launch's own, and capture again on the next run
                             (gh-ocannl-1872). *)
                          Stdio.eprintf
                            "ocannl: the %s graph of routine %s was refused device memory (%s); \
                             running its segments plainly this time\n\
                             %!"
                            B.display_name name message;
                          run_plain ()
                      | Some { message; status; _ } ->
                          disable_and_run_plain (message ^ ": " ^ status)
                      | None -> Stdlib.Printexc.raise_with_backtrace exn backtrace)))
      in
      Some
        ( Task.Task
            {
              (* Holding [graphs] here keeps the registry's weak pointer alive exactly as long as
                 the routine's schedule. *)
              context_lifetime = (tasks, graphs);
              description = "graph-captured segments of " ^ name ^ " on " ^ stream_name;
              work;
            },
          fun () -> destroy_graphs graphs )
end
