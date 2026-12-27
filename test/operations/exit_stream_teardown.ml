(* gh-ocannl-1036: device streams are torn down at process exit, and a busy device cannot hold the
   process there.

   A HIP stream that is never destroyed makes the ROCm runtime print `Resource leak detected by
   SharedSignalPool, 77 Signals leaked.` when the process ends -- a pure-HIP probe leaks exactly 77
   whatever the workload when it skips `hipStreamDestroy`, and every OCANNL hip process did, because
   nothing destroyed the one stream per device at exit. The HIP backend now registers an [at_exit]
   teardown ([Utils.bounded_exit_teardown]); this test runs [exit_stream_teardown_child] and reads
   what the child's exit left on its stderr, which is the only place the runtime reports it.

   Each property has a negative control. On hip, the teardown leaves no leak report, and with the
   teardown off ([exit_stream_teardown_timeout=0]) the report comes back -- so a clean run cannot
   pass for a ROCr build that stopped reporting leaks, which is skipped as vacuous instead. A
   routine whose segments were graph-captured and are still cached at exit must not bring the report
   back either (gh-ocannl-1445): the teardown destroys the cached graphs before the stream, and the
   child reports how many there were, so the claim cannot pass over a run that captured none.

   The CUDA backend destroys its streams at exit too (gh-ocannl-1048), but the CUDA driver reports
   nothing when one outlives the process. So on both, the child prints the outcome the backend's
   teardown reached for each device stream ([Utils.exit_teardown_observer]): torn down with the
   teardown on, disabled with it off. An outcome only says the teardown returned, so the child also
   reads the driver's census of live streams before exit and once the teardown settled: none left
   with it on, all of them with it off.

   The bound is the other property: a crashing or hung process must not be held at exit. On hip and
   cuda, a stream with seconds of work queued at exit holds the teardown for the bound and no longer
   (that stream then goes undestroyed, and reported). On every backend, a stand-in stream that never
   becomes idle, and whose teardown would hang for an hour, delays exit by the bound and no more, on
   a normal exit and on an uncaught exception alike, while an idle one is torn down and a timeout of
   0 tears nothing down. A hung GPU cannot be staged on demand, so the stand-in exercises the same
   helper through a real [at_exit] in a real process. *)

open Base
open Stdio
open Verdict.Claims

let child_exe = (Sys.get_argv ()).(1)
let bound = 0.5
let leak_substring = "Signals leaked"

(* Longer than any child here should take by far -- the slowest, on hip, compiles one matmul and
   waits out a 0.5s bound -- yet short of a suite's own job timeout, so a child that hangs at exit
   (the regression this test exists to catch) fails the claims instead of stalling the suite. *)
let child_deadline = 120.

(* Runs the child with [args], stdout and stderr each to their own file; the environment, and so
   OCANNL_BACKEND, is inherited. Returns the exit code (a signal, or being killed at the deadline,
   counts as 255), the wall time and both outputs. *)
let run_child args =
  let out_path = Stdlib.Filename.temp_file "ocannl-exit-teardown-" ".out" in
  let err_path = Stdlib.Filename.temp_file "ocannl-exit-teardown-" ".err" in
  let open_w path = Unix.openfile path [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
  let out_fd = open_w out_path and err_fd = open_w err_path in
  let started = Mtime_clock.counter () in
  let elapsed () = Mtime.Span.to_float_ns (Mtime_clock.count started) /. 1e9 in
  let pid =
    Unix.create_process child_exe (Array.of_list (child_exe :: args)) Unix.stdin out_fd err_fd
  in
  Unix.close out_fd;
  Unix.close err_fd;
  let rec reap () =
    match Unix.waitpid [ Unix.WNOHANG ] pid with
    | 0, _ when Float.(elapsed () < child_deadline) ->
        Unix.sleepf 0.005;
        reap ()
    | 0, _ ->
        eprintf "child %s still running after %gs: killed (not part of the golden)\n%!"
          (String.concat ~sep:" " args) child_deadline;
        (try Unix.kill pid Stdlib.Sys.sigkill with Unix.Unix_error _ -> ());
        ignore (Unix.waitpid [] pid : int * Unix.process_status);
        255
    | _, Unix.WEXITED c -> c
    | _, (WSIGNALED _ | WSTOPPED _) -> 255
  in
  let code = reap () in
  let seconds = elapsed () in
  let read path =
    let s = In_channel.read_all path in
    (try Stdlib.Sys.remove path with _ -> ());
    s
  in
  (code, seconds, read out_path, read err_path)

let leaked_signals err =
  String.split_lines err
  |> List.sum
       (module Int)
       ~f:(fun line ->
         match String.substr_index line ~pattern:leak_substring with
         | None -> 0
         | Some i ->
             String.prefix line i |> String.rstrip |> String.split ~on:' ' |> List.last
             |> Option.bind ~f:Int.of_string_opt |> Option.value ~default:1)

let backend_of out =
  String.split_lines out
  |> List.find_map ~f:(String.chop_prefix ~prefix:"backend: ")
  |> Option.value ~default:"<none>"

let device_arms () =
  (* Both arms pin the setting on the command line, which outranks an ambient one. *)
  let on_code, _, on_out, on_err =
    run_child
      [
        "device";
        Printf.sprintf "--ocannl_exit_stream_teardown_timeout=%g"
          Utils.default_exit_stream_teardown_timeout;
      ]
  in
  let off_code, _, off_out, off_err =
    run_child [ "device"; "--ocannl_exit_stream_teardown_timeout=0" ]
  in
  let on_leaks = leaked_signals on_err and off_leaks = leaked_signals off_err in
  eprintf
    "device children ran on %s / %s; %d signals reported leaked with the teardown, %d without (not \
     part of the golden)\n\
     %!"
    (backend_of on_out) (backend_of off_out) on_leaks off_leaks;
  p "both device children exit normally" (on_code = 0 && off_code = 0);
  (* On every backend: the program's own [at_exit], registered before the device opened, still reads
     the device (7 * 2 + 1), so the backend's teardown ran after it rather than under it. *)
  p "an at_exit handler registered before the device opened still reads it at exit"
    (String.is_substring on_out ~substring:"read at exit: 15\n");
  (* gh-ocannl-1048: where the exit teardown destroys device streams, it reports every opened
     device's stream torn down, and with the teardown off, disabled -- a direct reading, so it holds
     on cuda, whose driver reports nothing when a stream outlives the process. *)
  let stream_outcomes out =
    String.split_lines out
    |> List.filter_map ~f:(String.chop_prefix ~prefix:"exit teardown: ")
    |> List.filter_map ~f:(fun line ->
        match String.rsplit2 line ~on:':' with
        | Some (what, outcome) when String.is_substring what ~substring:" stream of device " ->
            Some (String.strip outcome)
        | _ -> None)
  in
  eprintf
    "device stream teardown outcomes: [%s] with the teardown, [%s] without (not part of the golden)\n\
     %!"
    (String.concat ~sep:"; " (stream_outcomes on_out))
    (String.concat ~sep:"; " (stream_outcomes off_out));
  let stream_leg =
    Verdict.leg
      ~when_:
        (List.mem Exit_stream_teardown_marker.stream_teardown_backends (backend_of on_out)
           ~equal:String.equal
        && String.equal (backend_of on_out) (backend_of off_out))
      ~on:(backend_of on_out) ()
  in
  in_leg ~leg:stream_leg "the exit teardown destroys every opened device stream" (fun label ->
      p_all label (stream_outcomes on_out) ~f:(String.equal "torn_down"));
  in_leg ~leg:stream_leg "with a timeout of 0, the exit teardown leaves every device stream"
    (fun label -> p_all label (stream_outcomes off_out) ~f:(String.equal "disabled"));
  (* The outcomes say the teardown returned; the driver's census says the streams are gone: with the
     teardown, from at least one before exit to none once it settled, and without it, as many after
     as before. *)
  let census out prefix =
    String.split_lines out
    |> List.filter_map ~f:(String.chop_prefix ~prefix)
    |> List.last |> Option.bind ~f:Int.of_string_opt
  in
  let before out = census out "live streams before exit: "
  and after out = census out "live streams after exit teardown: " in
  eprintf
    "live streams before/after exit: %s/%s with the teardown, %s/%s without (not part of the golden)\n\
     %!"
    (Option.value_map (before on_out) ~default:"?" ~f:Int.to_string)
    (Option.value_map (after on_out) ~default:"?" ~f:Int.to_string)
    (Option.value_map (before off_out) ~default:"?" ~f:Int.to_string)
    (Option.value_map (after off_out) ~default:"?" ~f:Int.to_string);
  in_leg ~leg:stream_leg "the exit teardown leaves no live stream" (fun label ->
      p label
        (Option.exists (before on_out) ~f:(fun n -> n >= 1)
        && Option.equal Int.equal (after on_out) (Some 0)));
  in_leg ~leg:stream_leg "with a timeout of 0, every stream live before exit stays live"
    (fun label ->
      p label
        (Option.exists (before off_out) ~f:(fun n -> n >= 1)
        && Option.equal Int.equal (after off_out) (before off_out)));
  (* On hip with a ROCr build that reports leaks, both claims are made; elsewhere both are skipped
     by name, in the order they are made (gh-ocannl-1703). *)
  let leg =
    Verdict.sub_leg
      (Verdict.leg
         ~when_:(String.equal (backend_of on_out) "hip" && String.equal (backend_of off_out) "hip")
         ~on:(backend_of on_out) ())
      ~when_:(lazy (off_leaks > 0))
      ~aggregation:`Environment ~on:"a ROCr build that does not report leaked signals"
  in
  in_leg ~leg "the exit teardown leaves no leaked-signal report" (fun label ->
      p label (on_leaks = 0));
  in_leg ~leg "without the teardown, the runtime reports leaked signals" (fun label ->
      p label (off_leaks > 0));
  off_leaks > 0

let fmt_opt_int = Option.value_map ~default:"no" ~f:Int.to_string

(* Shared harness for the graph-teardown child modes: runs [mode] with graph capture and exit
   teardown enabled, parses its reported fields and stderr leak count, and checks the same capture
   conditions on HIP and CUDA. The uncached cases also check the order of successful driver calls,
   independently of ROCm's leak report. *)
let run_graph_arm ~rocr_reports_leaks ?destroy_claim mode ~exit_claim ~leak_claim ~report ~check =
  let code, _, out, err =
    run_child
      [
        mode;
        "--ocannl_gpu_graph_capture=true";
        Printf.sprintf "--ocannl_exit_stream_teardown_timeout=%g"
          Utils.default_exit_stream_teardown_timeout;
      ]
  in
  let backend = backend_of out in
  let field prefix = String.split_lines out |> List.find_map ~f:(String.chop_prefix ~prefix) in
  let int_field prefix = Option.bind (field prefix) ~f:Int.of_string_opt in
  let leaks = leaked_signals err in
  report ~backend ~field ~int_field ~leaks;
  p exit_claim (code = 0);
  let captured () = check ~field ~int_field in
  Option.iter destroy_claim ~f:(fun claim ->
      let check_driver driver name =
        in_leg
          ~leg:(Verdict.leg ~when_:(String.equal backend driver) ~on:backend ())
          (name ^ " " ^ claim)
          (fun label ->
            let created = int_field "driver created: " in
            let before = int_field "driver destroyed before exit: " in
            let at_stream = int_field "driver destroyed before stream: " in
            let after = int_field "driver destroyed after teardown: " in
            eprintf
              "%s %s created/destroyed before exit/before stream/after teardown: %s/%s/%s/%s (not \
               part of the golden)\n\
               %!"
              mode name (fmt_opt_int created) (fmt_opt_int before) (fmt_opt_int at_stream)
              (fmt_opt_int after);
            p label
              (captured ()
              && Option.equal Int.equal created (int_field "created graphs: ")
              && Option.equal Int.equal before (Some 0)
              && Option.equal Int.equal at_stream created
              && Option.equal Int.equal after created))
      in
      check_driver "cuda" "CUDA";
      check_driver "hip" "HIP");
  if not (String.equal backend "hip") then skipped ~backend leak_claim
  else if not rocr_reports_leaks then
    skipped ~aggregation:`Environment ~backend:"a ROCr build that does not report leaked signals"
      leak_claim
  else p leak_claim (captured () && leaks = 0)

(* gh-ocannl-1445: a routine whose segments were graph-captured, still cached and unreleased at
   exit. Its instantiated graph used to outlive the process, and on hip that alone brought the
   leaked-signal report back with the stream teardown on (measured for gh-ocannl-1370). The child
   forces capture on, whatever the ambient configuration, and reports how many graphs the backend
   caches, so a clean exit cannot pass for a run that captured nothing. *)
let device_graph_arm ~rocr_reports_leaks =
  run_graph_arm ~rocr_reports_leaks "device_graph"
    ~exit_claim:"the graph-capturing device child exits normally"
    ~leak_claim:"graphs still cached at exit leave no leaked-signal report"
    ~report:(fun ~backend ~field:_ ~int_field ~leaks ->
      let cached = int_field "cached graphs at exit: " in
      eprintf
        "device_graph child ran on %s with %s cached graph(s) at exit; %d signals reported leaked \
         (not part of the golden)\n\
         %!"
        backend (fmt_opt_int cached) leaks)
    ~check:(fun ~field:_ ~int_field ->
      Option.exists (int_field "cached graphs at exit: ") ~f:(fun n -> n >= 1))

(* gh-ocannl-3073: a graph-captured routine dropped before syncing can have its [graph_cache]
   collected (dropping it from [graph_caches]'s weak registry) while [H.Graph.launch]'s
   [stream.args_lifetimes] keeps the instantiated [hipGraphExec] alive and promotes it to the major
   heap. After [Context.sync], the exec sits uncollected until process exit; tracking each
   instantiated exec directly in the device's weak registry ensures exit teardown still destroys it
   before the stream. Requiring a populated cache before GC and zero explicit destructions rules out
   a first-launch OOM fallback that already dropped and destroyed the exec. *)
let device_graph_orphaned_arm ~rocr_reports_leaks =
  run_graph_arm ~rocr_reports_leaks ~destroy_claim:"destroys every orphaned graph before the stream"
    "device_graph_orphaned" ~exit_claim:"the orphaned-graph device child exits normally"
    ~leak_claim:"graphs whose cache was collected before exit leave no leaked-signal report"
    ~report:(fun ~backend ~field:_ ~int_field ~leaks ->
      eprintf
        "device_graph_orphaned child ran on %s with %s created, %s destroyed, %s cached before gc, \
         %s cached at exit; %d signals reported leaked (not part of the golden)\n\
         %!"
        backend
        (fmt_opt_int (int_field "created graphs: "))
        (fmt_opt_int (int_field "destroyed graphs before exit: "))
        (fmt_opt_int (int_field "cached graphs before gc: "))
        (fmt_opt_int (int_field "cached graphs at exit: "))
        leaks)
    ~check:(fun ~field:_ ~int_field ->
      Option.exists (int_field "created graphs: ") ~f:(fun n -> n >= 1)
      && Option.exists (int_field "cached graphs before gc: ") ~f:(fun n -> n >= 1)
      && Option.equal Int.equal (int_field "destroyed graphs before exit: ") (Some 0)
      && Option.equal Int.equal (int_field "cached graphs at exit: ") (Some 0))

(* gh-ocannl-3073: if [H.Graph.destroy graph] raises [Sys.Break] right after [H.Graph.instantiate]
   succeeds, the break must escape [Context.run] and the instantiated exec — already registered in
   [device.dev.graph_execs] before template cleanup — must still be destroyed at process exit. *)
let device_graph_template_interrupt_arm ~rocr_reports_leaks =
  run_graph_arm ~rocr_reports_leaks
    ~destroy_claim:"destroys every graph left by a template interrupt before the stream"
    "device_graph_template_interrupt"
    ~exit_claim:"the template-interrupt graph device child exits normally"
    ~leak_claim:
      "a Break during template destruction still tears down the instantiated graph at exit"
    ~report:(fun ~backend ~field ~int_field ~leaks ->
      eprintf
        "device_graph_template_interrupt child ran on %s (interrupt=%s) with %s created, %s \
         destroyed, %s cached at exit; %d signals reported leaked (not part of the golden)\n\
         %!"
        backend
        (Option.value (field "interrupt outcome: ") ~default:"none")
        (fmt_opt_int (int_field "created graphs: "))
        (fmt_opt_int (int_field "destroyed graphs before exit: "))
        (fmt_opt_int (int_field "cached graphs at exit: "))
        leaks)
    ~check:(fun ~field ~int_field ->
      Option.equal String.equal (field "interrupt outcome: ") (Some "break_escaped")
      && Option.exists (int_field "created graphs: ") ~f:(fun n -> n >= 1)
      && Option.equal Int.equal (int_field "destroyed graphs before exit: ") (Some 0)
      && Option.equal Int.equal (int_field "cached graphs at exit: ") (Some 0))

let bound_flag = Printf.sprintf "--ocannl_exit_stream_teardown_timeout=%g" bound

(* The hung case on the device itself, as far as it can be staged: seconds of work queued and never
   synced. The backend's teardown must give up at the bound instead of draining the queue. What the
   driver does with the undestroyed stream after that is the driver's, so the claim is on the
   teardown's own duration, which the child times from an [at_exit] handler that runs after it. *)
let busy_device_arm () =
  let code, seconds, out, err = run_child [ "device_busy"; bound_flag ] in
  let backend = backend_of out in
  (* The teardown's own reading of how long it waited: nothing the child registers can run after the
     backend's handler, which the backend registers at its module initialization. *)
  let teardown_seconds =
    String.split_lines err
    |> List.find_map ~f:(fun line ->
        match String.substr_index line ~pattern:"still busy after " with
        | None -> None
        | Some i ->
            String.drop_prefix line (i + String.length "still busy after ")
            |> String.lsplit2 ~on:'s' |> Option.map ~f:fst
            |> Option.bind ~f:Float.of_string_opt)
  in
  eprintf
    "device_busy on %s: exit %d after %.3fs, of which the exit teardown %s (not part of the golden)\n\
     %!"
    backend code seconds
    (Option.value_map teardown_seconds ~default:"did not report" ~f:(Printf.sprintf "%.3fs"));
  String.split_lines err
  |> List.filter ~f:(fun l ->
      String.is_substring l ~substring:"queued" || String.is_substring l ~substring:"still busy")
  |> List.iter ~f:(eprintf "device_busy child: %s\n");
  in_leg
    ~leg:
      (Verdict.leg
         ~when_:
           (List.mem Exit_stream_teardown_marker.stream_teardown_backends backend
              ~equal:String.equal)
         ~on:backend ())
    "a device still busy at exit delays the teardown by the bound and no more"
    (fun label ->
      p label
        (code = 0
        && Option.exists teardown_seconds ~f:(fun t -> Float.(t >= bound && t < bound +. 5.))))

let stand_in_arms () =
  let busy mode ~expected_code ~label =
    let code, seconds, out, err = run_child [ mode; bound_flag ] in
    eprintf "%s: exit %d after %.3fs (not part of the golden)\n%!" mode code seconds;
    p (label ^ ": the exit code is the program's own") (code = expected_code);
    (* Two-sided: at least the bound, so the helper did wait for the stream; well under the hour the
       stand-in's teardown would take, so it did not wait past the bound. *)
    p
      (label ^ ": exit is delayed by the bound and no more")
      Float.(seconds >= bound && seconds < bound +. 30.);
    p
      (label ^ ": the busy stream's teardown is never called")
      (not (String.is_substring out ~substring:Exit_stream_teardown_marker.teardown));
    p
      (label ^ ": the outcome is still_busy, reported on stderr")
      (String.is_substring out ~substring:"outcome: still_busy"
      && String.is_substring err ~substring:"still busy");
    err
  in
  ignore (busy "never_idle" ~expected_code:0 ~label:"never-idle stream, normal exit" : string);
  let err =
    busy "never_idle_raise" ~expected_code:2 ~label:"never-idle stream, uncaught exception"
  in
  p "the uncaught exception is still reported after the teardown gave up"
    (String.is_substring err ~substring:"deliberate uncaught exception");
  (* An [inf] bound would poll forever; it falls back to the default instead. Two-sided against that
     default, which is what [Utils.bounded_exit_teardown] reads when the key is unset. *)
  let default_bound = Utils.default_exit_stream_teardown_timeout in
  let code, seconds, out, err =
    run_child [ "never_idle"; "--ocannl_exit_stream_teardown_timeout=inf" ]
  in
  eprintf "never_idle with an infinite bound: exit %d after %.3fs (not part of the golden)\n%!" code
    seconds;
  p "a non-finite bound falls back to the default, reported on stderr"
    (code = 0
    && Float.(seconds >= default_bound && seconds < default_bound +. 30.)
    && String.is_substring out ~substring:"outcome: still_busy"
    && String.is_substring err ~substring:"not a finite number");
  (* One bound for every resource, not one each: two never-idle stand-ins under a 1s bound tear down
     in under 2s, which a bound restarted per resource could not. Timed by the child around the
     teardown call alone: the process's wall time adds startup, which a loaded runner can stretch
     past the 1s margin. *)
  let code, seconds, out, _ =
    run_child [ "two_never_idle"; "--ocannl_exit_stream_teardown_timeout=1" ]
  in
  let teardown_seconds =
    String.split_lines out
    |> List.find_map ~f:(String.chop_prefix ~prefix:"teardown seconds: ")
    |> Option.bind ~f:Float.of_string_opt
  in
  eprintf
    "two_never_idle: exit %d after %.3fs, of which the teardown %s (not part of the golden)\n%!"
    code seconds
    (Option.value_map teardown_seconds ~default:"did not report" ~f:(Printf.sprintf "%.3fs"));
  p "two busy streams share one bound"
    (code = 0
    && Option.exists teardown_seconds ~f:(fun t -> Float.(t >= 1. && t < 2.))
    && List.count (String.split_lines out) ~f:(String.equal "outcome: still_busy") = 2);
  let code, _, out, _ = run_child [ "idle"; bound_flag ] in
  p "an idle stream is torn down at exit"
    (code = 0
    && String.is_substring out ~substring:Exit_stream_teardown_marker.teardown
    && String.is_substring out ~substring:"outcome: torn_down");
  let code, _, out, _ = run_child [ "idle"; "--ocannl_exit_stream_teardown_timeout=0" ] in
  p "a timeout of 0 turns the teardown off"
    (code = 0
    && (not (String.is_substring out ~substring:Exit_stream_teardown_marker.teardown))
    && String.is_substring out ~substring:"outcome: disabled")

let () =
  let rocr_reports_leaks = device_arms () in
  device_graph_arm ~rocr_reports_leaks;
  device_graph_orphaned_arm ~rocr_reports_leaks;
  device_graph_template_interrupt_arm ~rocr_reports_leaks;
  busy_device_arm ();
  stand_in_arms ()
