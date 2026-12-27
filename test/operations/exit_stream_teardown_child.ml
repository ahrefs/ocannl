(* The child processes [exit_stream_teardown] runs and watches from outside (gh-ocannl-1036): what
   happens at process exit can only be observed by a parent. The first argument picks the mode.

   [device] runs a small computation on the configured backend and exits normally. It prints the
   backend's name, so the parent reports which backend the run actually reached, and reads the
   result back from an [at_exit] handler registered before the device opened. Each outcome of the
   backend's own exit teardown is printed as [exit teardown: <what>: <outcome>] through
   [Utils.exit_teardown_observer] (gh-ocannl-1048).

   [device_busy] stages the hung case as far as real hardware can: seconds of work queued on the
   configured backend and never synced, then a normal exit. The backend's teardown reports how long
   it waited on stderr, since nothing registered in here can run after it.

   [device_graph] (gh-ocannl-1445) runs a fissioned routine twice, so a CUDA or HIP backend
   graph-captures its segments and caches the instantiated graph, prints how many graphs the backend
   caches, and exits normally without releasing the routine: the backend's exit teardown must
   destroy that graph too.

   [device_graph_orphaned] (gh-ocannl-3073) drops the routine before syncing and runs a full GC
   while [H.Graph.launch]'s [stream.args_lifetimes] still retains the instantiated exec: the
   [graph_cache] is collected and disappears from [graph_caches]'s weak registry, while the exec
   itself survives on the heap past [Context.sync] until exit. The GPU exit teardown must still
   destroy that orphaned exec before destroying the stream.

   [device_graph_template_interrupt] (gh-ocannl-3073) injects [Sys.Break] during the
   post-instantiate [H.Graph.destroy] template cleanup via [Interrupt_sweep.run_point]. The break
   must escape [Context.run], leaving the exec uncached, and the GPU exit teardown must still
   destroy it from the device's direct exec registry before destroying the stream.

   [never_idle] and [never_idle_raise] open no device. They run [Utils.bounded_exit_teardown] from
   an [at_exit] handler over a stand-in stream that never becomes idle and whose teardown would hang
   for an hour; the second then ends on an uncaught exception, which OCaml runs [at_exit] for too.
   [two_never_idle] runs two such stand-ins, which share one bound. [idle] runs one that is idle at
   once, so its teardown is due. *)

open Base
open Ocannl
open Nn_blocks.DSL_modules

(* A routine that fissions into several segments: the materialized intermediates cut the chain of
   two matmuls, so a CUDA or HIP backend graph-captures its segment launches. *)
let fissioned_chain () =
  let q = 32 in
  let matrix label ~modulus =
    TDSL.ndarray
      (Array.init (q * q)
         ~f:(Ll_test.cycle_flat ~dims:[| q; q |] ~modulus ~offset:(-2.) ~stride:1.))
      ~label:[ label ] ~input_dims:[ q ] ~output_dims:[ q ] ()
  in
  let qa = matrix "fc_a" ~modulus:11 and qb = matrix "fc_b" ~modulus:7 in
  let qc = matrix "fc_c" ~modulus:5 in
  let%op qd = qa + qb in
  let%op qe = qd * qc in
  let%op qg = qc * qe in
  Train.forward qg
  |> Ir.Assignments.with_requests
       [ (qd.Tensor.value, Ir.Tnode.Materialize); (qe.Tensor.value, Ir.Tnode.Materialize) ]

let keep_alive : (Context.t * Context.routine) option ref = ref None

(* One field of the backend's [Context.global_debug_info], when it reports it. *)
let debug_field ctx name =
  match Context.global_debug_info ctx with
  | Sexp.List (_ :: fields) ->
      List.find_map fields ~f:(function
        | Sexp.List [ Sexp.Atom n; Sexp.Atom v ] when String.equal n name -> Some v
        | _ -> None)
  | _ -> None

let outcome_name : Utils.exit_teardown_outcome -> string = function
  | Torn_down -> "torn_down"
  | Disabled -> "disabled"
  | Still_busy -> "still_busy"
  | Failed _ -> "failed"

let stand_in ?(count = 1) ~idle () =
  Stdlib.at_exit (fun () ->
      let started = Mtime_clock.counter () in
      Utils.bounded_exit_teardown
        (List.init count ~f:(fun k : Utils.exit_teardown_resource ->
             {
               what = "stand-in stream " ^ Int.to_string k;
               is_idle = (fun () -> idle);
               teardown =
                 (fun () ->
                   Stdio.printf "%s\n%!" Exit_stream_teardown_marker.teardown;
                   if not idle then Unix.sleepf 3600.);
             }))
      |> List.iter ~f:(fun outcome -> Stdio.printf "outcome: %s\n%!" (outcome_name outcome));
      (* The teardown call alone, without process startup, for claims too tight to absorb it. *)
      Stdio.printf "teardown seconds: %.3f\n%!"
        (Mtime.Span.to_float_ns (Mtime_clock.count started) /. 1e9))

(* [exec_destroy] is idempotent: count successful driver calls so visiting the same exec twice
   cannot count as two destructions. Each child opens one device stream and observes it until
   exit. *)
let graph_counts observe =
  let created = Atomic.make 0 and destroyed = Atomic.make 0 in
  let at_stream = Atomic.make (-1) in
  observe
    ~instantiated:(fun () -> Atomic.incr created)
    ~destroyed:(fun () -> Atomic.incr destroyed)
    ~stream_destroyed:(fun () ->
      ignore (Atomic.compare_and_set at_stream (-1) (Atomic.get destroyed) : bool));
  Utils.exit_teardown_observer :=
    Some
      (fun ~what:_ _ ->
        Stdio.printf "driver destroyed before stream: %d\ndriver destroyed after teardown: %d\n%!"
          (Atomic.get at_stream) (Atomic.get destroyed));
  fun () ->
    Stdio.printf "driver created: %d\ndriver destroyed before exit: %d\n%!" (Atomic.get created)
      (Atomic.get destroyed)

let observe_graphs ctx =
  match Context.backend_name ctx with
  | "cuda" -> graph_counts Exit_graph_cuda.observe
  | "hip" -> graph_counts Exit_graph_hip.observe
  | _ -> fun () -> ()

(* Once the exec loses its last strong owner, a GC finalizer could destroy it before teardown. OCaml
   defers other finalizers while one is running. Enter that window before dropping the launch
   reference or interrupting template cleanup, and run the real exit handlers inside it. *)
let through_exit ctx f =
  if
    List.mem Exit_stream_teardown_marker.stream_teardown_backends (Context.backend_name ctx)
      ~equal:String.equal
  then (
    Stdlib.Gc.finalise
      (fun _ ->
        f ();
        Stdlib.exit 0)
      (ref ());
    Gc_witness.settle ();
    failwith "graph exit probe did not run")
  else f ()

let () =
  (* Binary stdout: the driver matches "read at exit: 15\n" byte for byte, and Windows' text mode
     would end the line "\r\n". *)
  Stdlib.set_binary_mode_out Stdlib.stdout true;
  match Array.to_list (Sys.get_argv ()) |> List.tl_exn |> List.hd with
  | Some "device" ->
      (* The program's own [at_exit], registered before the device opens, reads the device at exit:
         the backend's teardown must not have destroyed the stream under it. *)
      let read_at_exit = ref (fun () -> ()) in
      Stdlib.at_exit (fun () -> !read_at_exit ());
      Tensor.unsafe_reinitialize ();
      let ctx = Context.auto () in
      let%op y = ({ hey = 7.0 } * ([ 2.0 ] : q)) + ([ 1.0 ] : p) in
      let ctx = Train.forward_once ctx y in
      Stdio.printf "backend: %s\n%!" (Context.backend_name ctx);
      (* gh-ocannl-1048: nothing registered here runs after the backend's own teardown, so the
         teardown reports each resource's outcome through the observer, with the driver's census of
         live streams read before exit and again once the teardown settled: an outcome alone says
         the teardown returned, the census that the stream is gone. *)
      let live_streams () = Option.value (debug_field ctx "live_streams") ~default:"none" in
      Stdio.printf "live streams before exit: %s\n%!" (live_streams ());
      Utils.exit_teardown_observer :=
        Some
          (fun ~what outcome ->
            Stdio.printf "exit teardown: %s: %s\n%!" what (outcome_name outcome);
            Stdio.printf "live streams after exit teardown: %s\n%!" (live_streams ()));
      read_at_exit :=
        fun () -> Stdio.printf "read at exit: %g\n%!" (Context.get_values ctx y.Tensor.value).(0)
  | Some "device_busy" ->
      Tensor.unsafe_reinitialize ();
      let ctx = Context.auto () in
      (* Large enough that the device, not the host's submission of it, bounds a run's time. *)
      let n = 2048 in
      let a = TDSL.range_of_shape ~output_dims:[ n ] ~input_dims:[ n ] () in
      let b = TDSL.range_of_shape ~output_dims:[ n ] ~input_dims:[ n ] () in
      let%op c = a * b in
      (* Only on hip and cuda, the backends that tear their streams down at exit: elsewhere the
         driver skips the claim, and a synchronous backend would spend the seconds below right
         here. *)
      let runs, one_run =
        if
          not
            (List.mem Exit_stream_teardown_marker.stream_teardown_backends
               (Context.backend_name ctx) ~equal:String.equal)
        then (0, 0.)
        else
          let ctx, routine = Train.to_routine ctx Train.IDX.empty (Train.forward c) in
          let ctx = Context.run ctx routine in
          Context.sync ctx;
          (* Amortized over a batch, so one sync's latency does not pass for device time. *)
          let batch = 20 in
          let started = Mtime_clock.counter () in
          for _ = 1 to batch do
            ignore (Context.run ctx routine : Context.t)
          done;
          Context.sync ctx;
          let one_run =
            Mtime.Span.to_float_ns (Mtime_clock.count started) /. 1e9 /. Float.of_int batch
          in
          (* Seconds of queued work, far past the bound the driver passes, left unsynced. *)
          let runs = Int.of_float (Float.round_up (3. /. Float.max one_run 1e-4)) in
          for _ = 1 to runs do
            ignore (Context.run ctx routine : Context.t)
          done;
          (runs, one_run)
      in
      Stdio.printf "backend: %s\n%!" (Context.backend_name ctx);
      Stdio.eprintf "queued %d runs of %.4fs each without a sync (not part of the golden)\n%!" runs
        one_run
  | Some "device_graph" ->
      Tensor.unsafe_reinitialize ();
      let ctx = Context.auto () in
      let ctx, routine = Context.compile ctx (fissioned_chain ()) Ir.Indexing.Empty in
      let ctx = Context.run ctx routine in
      let ctx = Context.run ctx routine in
      Context.sync ctx;
      let cached = debug_field ctx "live_graph_execs" in
      (* Rooted to the end of the process: the backend's cache registry holds the cache weakly, and
         collecting it before exit teardown could let the binding's finalizer destroy the graph
         instead, which the claim would then credit to the teardown ([device_graph_orphaned] pins
         the case where the cache is collected while the exec survives to exit). *)
      keep_alive := Some (ctx, routine);
      Stdio.printf "backend: %s\n%!" (Context.backend_name ctx);
      Stdio.printf "cached graphs at exit: %s\n%!" (Option.value cached ~default:"none")
  | Some "device_graph_orphaned" ->
      Tensor.unsafe_reinitialize ();
      let ctx0 = Context.auto () in
      let before_exit = observe_graphs ctx0 in
      let run_and_drop () =
        let ctx, routine = Context.compile ctx0 (fissioned_chain ()) Ir.Indexing.Empty in
        (* Capture, instantiate and launch once; verify the cache is populated while [ctx] and
           [routine] are still rooted (ruling out a first-launch OOM fallback that already destroyed
           the exec), then drop both before syncing so the stream's [args_lifetimes] keeps the exec
           reachable across GC while [graph_cache] is collected. *)
        let ctx = Context.run ctx routine in
        let cached_before = debug_field ctx "live_graph_execs" in
        ignore (Stdlib.Sys.opaque_identity (ctx, routine) : Context.t * Context.routine);
        cached_before
      in
      let cached_before = run_and_drop () in
      Gc_witness.settle ();
      through_exit ctx0 (fun () ->
          Context.sync ctx0;
          before_exit ();
          let created = debug_field ctx0 "graph_execs_created" in
          let destroyed = debug_field ctx0 "graph_execs_destroyed" in
          let cached = debug_field ctx0 "live_graph_execs" in
          Stdio.printf "backend: %s\n%!" (Context.backend_name ctx0);
          Stdio.printf "created graphs: %s\n%!" (Option.value created ~default:"none");
          Stdio.printf "destroyed graphs before exit: %s\n%!"
            (Option.value destroyed ~default:"none");
          Stdio.printf "cached graphs before gc: %s\n%!"
            (Option.value cached_before ~default:"none");
          Stdio.printf "cached graphs at exit: %s\n%!" (Option.value cached ~default:"none"))
  | Some "device_graph_template_interrupt" ->
      Tensor.unsafe_reinitialize ();
      let ctx0 = Context.auto () in
      let before_exit = observe_graphs ctx0 in
      let ctx, routine = Context.compile ctx0 (fissioned_chain ()) Ir.Indexing.Empty in
      let within frames = List.exists frames ~f:(String.is_substring ~substring:"Graph.destroy") in
      through_exit ctx0 (fun () ->
          let r =
            Interrupt_sweep.run_point ~within ~k:1 (fun () ->
                ignore (Context.run ctx routine : Context.t))
          in
          Context.sync ctx0;
          before_exit ();
          let created = debug_field ctx0 "graph_execs_created" in
          let destroyed = debug_field ctx0 "graph_execs_destroyed" in
          let cached = debug_field ctx0 "live_graph_execs" in
          let interrupt_outcome =
            match (r.fired, r.escaped) with
            | true, true -> "break_escaped"
            | true, false -> "break_swallowed"
            | false, _ -> "not_fired"
          in
          Stdio.printf "backend: %s\n%!" (Context.backend_name ctx0);
          Stdio.printf "interrupt outcome: %s\n%!" interrupt_outcome;
          Stdio.printf "created graphs: %s\n%!" (Option.value created ~default:"none");
          Stdio.printf "destroyed graphs before exit: %s\n%!"
            (Option.value destroyed ~default:"none");
          Stdio.printf "cached graphs at exit: %s\n%!" (Option.value cached ~default:"none"))
  | Some "never_idle" -> stand_in ~idle:false ()
  | Some "two_never_idle" -> stand_in ~count:2 ~idle:false ()
  | Some "never_idle_raise" ->
      stand_in ~idle:false ();
      failwith "exit_stream_teardown_child: deliberate uncaught exception"
  | Some "idle" -> stand_in ~idle:true ()
  | _ ->
      failwith
        "exit_stream_teardown_child: expected \
         device|device_busy|device_graph|device_graph_orphaned|device_graph_template_interrupt|never_idle|two_never_idle|never_idle_raise|idle"
