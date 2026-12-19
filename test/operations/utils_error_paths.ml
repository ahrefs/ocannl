(* Error paths of [Utils] (ahrefs/ocannl#2649, audit findings FND-D1 and FND-D2, ahrefs/ocannl#2754
   and ahrefs/ocannl#2767).

   1. The stdout-capture window's failure reports. When the reader domain of
   [Utils.capture_stdout_logs] fails, it reports the exception and its backtrace on stderr, and the
   joining side reports the join's failure; each report is lines of its own. The reader is made to
   fail by pointing file descriptor 1 at a file opened read-only: the window forwards a line that is
   not a log line to the original stdout, and that write fails. Both joining paths are run, with the
   window's body returning and raising. Their formats once spelled the newlines as a literal
   backslash-n, so everything ran together on one line. A processor registered before the reader
   fails must never run, including in a later window.

   A processor can also raise while processing logs from a failed window body. Its registration must
   be cleared before the next window opens.

   Each capture window owns its processors and restores the enclosing window's on exit, on every
   path. In a nested pair sharing one prefix, the inner processor has received only the line printed
   inside its window when that window returns, and the outer one receives the lines printed before,
   inside and after it in one call, in that order, also when the inner body raises. An inner
   processor's failure reaches the inner window's caller, and a failing processor does not keep the
   ones after it from their lines. A program line begun and flushed before a nested window and
   finished after it reaches stdout byte for byte, with a log line written to the descriptor in
   between (as a kernel's [printf] is) collected; so do a line merely containing the log prefix and
   an unended last line. A processor registered with no window open is dropped: the next window
   never calls it, though it prints its prefix. Turning capture off inside an open window leaves
   stdout captured, so a processor registered then is still served. A window a processor opens,
   after its own window has closed, captures for itself, and so does a logged launch made there:
   [Utils.routine_log_window] opens and drains a window of its own, and no log line reaches the
   process's stdout.

   The window's reader reads bytes, not lines: a log line written while a nested window holds the
   program's unfinished line, a continuation starting like a log line, a carriage return and a line
   longer than a read all reach stdout unchanged. A nested window refused a descriptor partway
   through its setup releases what it took and restores stdout, so the enclosing window still
   closes. One capture window is live per process at a time, and only its own domain may use it: a
   window opened, a logged launch made or a log processor registered from another domain beside it
   is refused with a failure naming both domains, and the live window still serves its own line.
   These run in a child process under a watchdog alarm, since their failure is a hang, as does a
   processor joining another domain whose logged launch opens a window: the outermost window's
   domain gives up its ownership before its processors run. A nested window opened inside a log
   line, or inside a possible log prefix, leaves that line as it was, its record following the
   line's. Bytes held back until end of file fail the window when they cannot be written. A window
   refuses an empty log prefix.

   2. The artifacts directories. [Utils.log_files_dir] creates [log_files/<prefix>/], and the base
   alone when only the prefix's directory is missing, by explicit checks: they were [assert]s used
   as control flow, which [-noassert] skips, creating nothing. Creation stays best effort: a
   directory that cannot be made (a regular file in the way) still answers its path, since callers
   resolve paths they never write. A writer that cannot see its own open fail (a cc kernel's [fopen]
   of its log) asks [Utils.require_artifact_dir], which refuses that directory with a [Sys_error]
   naming it. [Utils.build_files_dir] shares the helper; a test leaves that one to generated-code
   reads ([Test_utils.Generated]). Each leg runs in a fresh directory below the test's own, so the
   configuration is still found up the tree, with a prefix stated so that the two levels differ
   whatever [build_files_prefix] the run was given. *)

open Base
open Verdict.Claims

(* [f file] with file descriptor 1 pointing at a fresh temporary [file] opened with [flags];
   descriptor 1 is restored and the file removed on every path. *)
let with_stdout_at_temp_file flags f =
  Stdio.Out_channel.flush Stdio.stdout;
  let file = Stdlib.Filename.temp_file "utils_error_paths" ".txt" in
  let saved = Unix.dup Unix.stdout in
  Exn.protect
    ~finally:(fun () ->
      Unix.dup2 saved Unix.stdout;
      Unix.close saved;
      try Stdlib.Sys.remove file with Sys_error _ -> ())
    ~f:(fun () ->
      let fd = Unix.openfile file flags 0 in
      Exn.protect ~finally:(fun () -> Unix.close fd) ~f:(fun () -> Unix.dup2 fd Unix.stdout);
      f file)

(* [f ()] with file descriptor 1 pointing at a file opened read-only, so that every write to it
   fails. *)
let with_unwritable_stdout f = with_stdout_at_temp_file [ Unix.O_RDONLY ] (fun _ -> f ())

(* What [f ()] writes to file descriptor 1, byte for byte. *)
let stdout_of f =
  with_stdout_at_temp_file [ Unix.O_WRONLY ] (fun file ->
      f ();
      Stdio.Out_channel.flush Stdio.stdout;
      Stdio.In_channel.read_all file)

let with_stdout_capture f =
  let saved_log = Utils.settings.debug_log_from_routines
  and saved_level = Utils.settings.log_level in
  Exn.protect
    ~finally:(fun () ->
      Utils.settings.debug_log_from_routines <- saved_log;
      Utils.settings.log_level <- saved_level)
    ~f:(fun () ->
      (* The window captures only while routine logging is on. *)
      Utils.settings.debug_log_from_routines <- true;
      Utils.settings.log_level <- 2;
      (* Capture can be turned off; this is about the capture, so it is on here. *)
      Utils.with_stated_config [ ("never_capture_stdout", "false") ] f)

let failing_window ?(text = "a line that is not a log line\n") ~body_raises ~process_logs () =
  with_stdout_capture @@ fun () ->
  (* Not echoed: the expected reports would read as failures in a green build's output. A failed
     claim below prints them instead. *)
  Stderr_capture.capture ~echo:false (fun () ->
      with_unwritable_stdout (fun () ->
          match
            Utils.capture_stdout_logs (fun () ->
                Utils.add_log_processor ~prefix:"test" process_logs;
                Stdio.print_string text;
                if body_raises then failwith "the window's body failed")
          with
          | () -> false
          | exception _ -> true))

let starts_with prefix line = String.is_prefix line ~prefix

(* Scenarios that can hang their process run in a child of the test, under a watchdog alarm; each
   exits 0 when its outcome holds. *)
let print_tagged text = Stdio.print_endline (!Utils.captured_log_prefix ^ text)

(* Straight to descriptor 1, below the program's stdout buffer, as a kernel's device-side [printf]
   reaches it. *)
let write_tagged text =
  let line = !Utils.captured_log_prefix ^ text ^ "\n" in
  ignore (Unix.write_substring Unix.stdout line 0 (String.length line) : int)

(* With [free] descriptors left under the child's limit, a nested window's setup is refused partway:
   after one descriptor its pipe, after three its reader's duplicate of stdout. The enclosing window
   must still reach its end of file, restore stdout and serve its processor. *)
let nested_setup_refused free =
  with_stdout_capture @@ fun () ->
  let stdout_before = (Unix.fstat Unix.stdout).st_ino in
  let served = ref [] and refused = ref false and enough = ref false in
  Utils.capture_stdout_logs (fun () ->
      Utils.add_log_processor ~prefix:"scope:" (fun lines -> served := !served @ lines);
      let rec exhaust held =
        match Unix.openfile "/dev/null" [ Unix.O_RDONLY ] 0 with
        | fd -> exhaust (fd :: held)
        | exception Unix.Unix_error (EMFILE, _, _) -> held
      in
      let held = exhaust [] in
      enough := List.length held >= free;
      let freed, kept = List.split_n held free in
      List.iter freed ~f:Unix.close;
      (match Utils.capture_stdout_logs (fun () -> ()) with
      | () -> ()
      | exception Unix.Unix_error (EMFILE, _, _) -> refused := true);
      List.iter kept ~f:Unix.close;
      print_tagged "scope:after");
  !enough && !refused
  && (Unix.fstat Unix.stdout).st_ino = stdout_before
  && List.equal String.equal !served [ "after" ]

(* [f ()] in a domain of its own while another domain holds a capture window open: whether [f]
   raised a failure naming both domains, and whether the holding window still served its own line.
   One capture window is live per process at a time, and only its own domain may use it. *)
let refused_beside_other_window f =
  with_stdout_capture @@ fun () ->
  let holder_open = Atomic.make false and attempted = Atomic.make false in
  let holder_id = Atomic.make (-1) and holder_lines = ref [] in
  let await flag =
    while not (Atomic.get flag) do
      Domain.cpu_relax ()
    done
  in
  let holder =
    Domain.spawn (fun () ->
        Utils.capture_stdout_logs (fun () ->
            Atomic.set holder_id (Stdlib.Domain.self () :> int);
            Utils.add_log_processor ~prefix:"holder:" (fun lines -> holder_lines := lines);
            Atomic.set holder_open true;
            await attempted;
            print_tagged "holder:line"))
  in
  let attempt =
    Domain.spawn (fun () ->
        await holder_open;
        let names_both msg =
          List.for_all
            [ Atomic.get holder_id; (Stdlib.Domain.self () :> int) ]
            ~f:(fun id -> String.is_substring msg ~substring:(Printf.sprintf "domain %d" id))
        in
        Exn.protect
          ~finally:(fun () -> Atomic.set attempted true)
          ~f:(fun () -> match f () with () -> false | exception Failure msg -> names_both msg))
  in
  let refused = Domain.join attempt in
  Domain.join holder;
  refused && List.equal String.equal !holder_lines [ "line" ]

(* A processor of the outermost window joins a domain whose logged launch opens a window of its own,
   as [routine_log_window] does under stream files: the window's domain must have given up its
   ownership by then. *)
let processor_joins_launch () =
  with_stdout_capture @@ fun () ->
  let launched = ref [] in
  Utils.capture_stdout_logs (fun () ->
      Utils.add_log_processor ~prefix:"scope:" (fun _ ->
          Domain.join
          @@ Domain.spawn (fun () ->
              Utils.with_stated_config
                [ ("debug_log_to_stream_files", "true") ]
                (fun () ->
                  Utils.routine_log_window
                    ~drain:(fun () -> ())
                    (fun () ->
                      Utils.add_log_processor ~prefix:"launch:" (fun lines -> launched := lines);
                      print_tagged "launch:from a worker")))));
  List.equal String.equal !launched [ "from a worker" ]

let () =
  match Stdlib.Sys.argv with
  | [| _; "--child"; scenario |] ->
      ignore (Unix.alarm 60 : int);
      let holds =
        match scenario with
        | "nested-setup-refused-1" -> nested_setup_refused 1
        | "nested-setup-refused-3" -> nested_setup_refused 3
        | "window-beside-other-window" ->
            refused_beside_other_window (fun () -> Utils.capture_stdout_logs (fun () -> ()))
        | "processor-joins-launch" -> processor_joins_launch ()
        | "launch-beside-other-window" ->
            refused_beside_other_window (fun () ->
                Utils.with_stated_config
                  [ ("debug_log_to_stream_files", "true") ]
                  (fun () ->
                    Utils.routine_log_window
                      ~drain:(fun () -> write_tagged "launch:from the drain")
                      (fun () -> Utils.add_log_processor ~prefix:"launch:" (fun _ -> ()))))
        | "registration-beside-other-window" ->
            refused_beside_other_window (fun () ->
                Utils.add_log_processor ~prefix:"launch:" (fun _ -> ()))
        | _ -> false
      in
      Stdlib.exit (if holds then 0 else 1)
  | _ -> ()

(* Whether the child running [scenario] exits 0; [fd_limit] caps its descriptors. *)
let child_holds ?fd_limit scenario =
  let exe = Stdlib.Sys.executable_name in
  let program, argv =
    match fd_limit with
    | None -> (exe, [| exe; "--child"; scenario |])
    | Some limit ->
        ( "/bin/sh",
          [|
            "/bin/sh";
            "-c";
            Printf.sprintf "ulimit -n %d && exec \"$0\" --child %s" limit scenario;
            exe;
          |] )
  in
  let null = Unix.openfile "/dev/null" [ Unix.O_RDWR ] 0 in
  let pid =
    Exn.protect
      ~finally:(fun () -> Unix.close null)
      ~f:(fun () -> Unix.create_process program argv null null Unix.stderr)
  in
  match Unix.waitpid [] pid with _, WEXITED 0 -> true | _ -> false

let () =
  List.iter
    [ (false, "arg succeeded"); (true, "arg failed") ]
    ~f:(fun (body_raises, path) ->
      let processor_ran = ref false in
      let raised, text =
        failing_window ~body_raises ~process_logs:(fun _ -> processor_ran := true) ()
      in
      let lines = String.split_lines text in
      let failed_before = List.length (Verdict.failed_checks ()) in
      pf "%s: the window raises" path raised;
      pf "%s: the last report ends its line" path (String.is_suffix text ~suffix:"\n");
      let label = Printf.sprintf "%s: %s" path in
      p_exists
        (label "the reader's report starts a line")
        lines
        ~f:(starts_with "Exception in stdout reader domain: ");
      p_exists
        (label "the backtrace header is a line of its own")
        lines ~f:(String.equal "Backtrace:");
      p_exists
        (label "the join's report starts a line")
        lines
        ~f:(starts_with ("Exception while joining reader domain (" ^ path ^ "): "));
      p_none
        (label "no report line holds a literal backslash-n")
        lines
        ~f:(String.is_substring ~substring:"\\n");
      with_stdout_capture (fun () -> Utils.capture_stdout_logs (fun () -> ()));
      p (label "a processor registered before reader failure never runs") (not !processor_ran);
      if List.length (Verdict.failed_checks ()) > failed_before then
        List.iter lines ~f:(Stdio.eprintf "%s: captured stderr: %s\n" path))

(* Bytes the reader holds back until end of file -- a possible log prefix, a possible marker -- are
   written only then, and that write failing fails the window too. *)
let () =
  List.iter
    [
      ("a held possible log prefix", String.prefix !Utils.captured_log_prefix 1);
      ("a held possible marker", "\000o");
    ]
    ~f:(fun (what, text) ->
      let processor_ran = ref false in
      let raised, _ =
        failing_window ~text ~body_raises:false ~process_logs:(fun _ -> processor_ran := true) ()
      in
      pf "%s, unwritable at end of file: the window raises" what raised;
      pf "%s, unwritable at end of file: the processor never runs" what (not !processor_ran))

let () =
  with_stdout_capture @@ fun () ->
  let exception Body_failed in
  let exception Processor_failed in
  let processor_failed f =
    match Utils.capture_stdout_logs f with () -> false | exception Processor_failed -> true
  in
  let raised =
    processor_failed (fun () ->
        Utils.add_log_processor ~prefix:"test" (fun _ -> raise Processor_failed);
        raise Body_failed)
  in
  (* The exception witnesses that the processor ran during unwinding. *)
  p "the processor raises while the window unwinds" raised;
  p "the next window runs without the failed processor" (not (processor_failed (fun () -> ())))

let () =
  with_stdout_capture @@ fun () ->
  let print_log text = Stdio.print_endline (!Utils.captured_log_prefix ^ "scope:" ^ text) in
  (* A processor recording the lines of each of its calls, in call order. *)
  let received () =
    let calls = ref [] in
    (calls, fun logs -> calls := !calls @ [ logs ])
  in
  let calls_are calls want = List.equal (List.equal String.equal) !calls want in
  let outer, outer_processor = received () and inner, inner_processor = received () in
  let inner_on_return = ref [] in
  Utils.capture_stdout_logs (fun () ->
      Utils.add_log_processor ~prefix:"scope:" outer_processor;
      print_log "before";
      Utils.capture_stdout_logs (fun () ->
          Utils.add_log_processor ~prefix:"scope:" inner_processor;
          print_log "inside");
      inner_on_return := !inner;
      print_log "after");
  p "the outer processor receives the lines before, inside and after the inner window, in one call"
    (calls_are outer [ [ "before"; "inside"; "after" ] ]);
  p "the inner processor has received only the line inside its window when that window returns"
    (List.equal (List.equal String.equal) !inner_on_return [ [ "inside" ] ]);
  p "the inner processor runs only at its own window's close" (calls_are inner [ [ "inside" ] ]);
  let exception Inner_failed in
  let outer, outer_processor = received () and inner, inner_processor = received () in
  let inner_on_return = ref [] in
  Utils.capture_stdout_logs (fun () ->
      Utils.add_log_processor ~prefix:"scope:" outer_processor;
      (try
         Utils.capture_stdout_logs (fun () ->
             Utils.add_log_processor ~prefix:"scope:" inner_processor;
             print_log "inside";
             raise Inner_failed)
       with Inner_failed -> ());
      inner_on_return := !inner;
      print_log "after");
  p "after a failed inner window, the outer processor receives the lines inside and after it"
    (calls_are outer [ [ "inside"; "after" ] ]);
  p "a failed inner window serves its processor its line before it unwinds"
    (List.equal (List.equal String.equal) !inner_on_return [ [ "inside" ] ]);
  let exception Inner_processor_failed in
  let outer, outer_processor = received () in
  let caught_at_inner = ref false in
  Utils.capture_stdout_logs (fun () ->
      Utils.add_log_processor ~prefix:"scope:" outer_processor;
      (try
         Utils.capture_stdout_logs (fun () ->
             Utils.add_log_processor ~prefix:"scope:" (fun _ -> raise Inner_processor_failed);
             print_log "inside")
       with Inner_processor_failed -> caught_at_inner := true);
      print_log "after");
  p "an inner processor's failure reaches the caller of the inner window" !caught_at_inner;
  p "the outer processor is still served the lines inside and after that window"
    (calls_are outer [ [ "inside"; "after" ] ]);
  let exception Processor_failed in
  let second, second_processor = received () in
  let raised =
    match
      Utils.capture_stdout_logs (fun () ->
          Utils.add_log_processor ~prefix:"scope:" (fun _ -> raise Processor_failed);
          Utils.add_log_processor ~prefix:"scope:" second_processor;
          print_log "served")
    with
    | () -> false
    | exception Processor_failed -> true
  in
  p "a window whose processor fails raises that failure" raised;
  p "a processor registered after the failing one is still served its line"
    (calls_are second [ [ "served" ] ]);
  let outer, outer_processor = received () in
  let incidental = "status: " ^ !Utils.captured_log_prefix ^ " ready" in
  let continued = !Utils.captured_log_prefix ^ "scope:ready" in
  let long_fragment = String.make 65535 'x' in
  let process_stdout =
    stdout_of (fun () ->
        Utils.capture_stdout_logs (fun () ->
            Utils.add_log_processor ~prefix:"scope:" outer_processor;
            (* Flushed, as a progress message can be, so the window opens inside the line. *)
            Stdio.print_string "a line begun ";
            Stdio.Out_channel.flush Stdio.stdout;
            Utils.capture_stdout_logs (fun () -> write_tagged "scope:inside");
            Stdio.print_endline "and finished around a nested window";
            Stdio.print_endline incidental;
            (* The line a nested window opens inside goes on after it, even where its rest starts
               like a log line. *)
            Stdio.print_string "status: ";
            Stdio.Out_channel.flush Stdio.stdout;
            Utils.capture_stdout_logs (fun () -> write_tagged "scope:between");
            Stdio.print_endline continued;
            Stdio.print_string "progress\r\n";
            (* Longer than a read: the window opens wherever the reads split the line. *)
            Stdio.print_string long_fragment;
            Stdio.Out_channel.flush Stdio.stdout;
            Utils.capture_stdout_logs (fun () -> write_tagged "scope:long");
            Stdio.print_endline "";
            write_tagged "scope:crlf\r";
            (* A nested window opened inside a log line, and inside a possible log prefix: its
               marker leaves the line as it was, and its record follows the line's. *)
            Stdio.print_string (!Utils.captured_log_prefix ^ "scope:before");
            Stdio.Out_channel.flush Stdio.stdout;
            Utils.capture_stdout_logs (fun () -> write_tagged "scope:nested in a log line");
            Stdio.print_endline "";
            Stdio.print_string (String.prefix !Utils.captured_log_prefix 1);
            Stdio.Out_channel.flush Stdio.stdout;
            Utils.capture_stdout_logs (fun () -> write_tagged "scope:nested in a prefix");
            Stdio.print_endline (String.drop_prefix !Utils.captured_log_prefix 1 ^ "scope:after");
            Stdio.print_string "an unended last line"))
  in
  p "the log lines written around the program's lines reach the outer processor, in order"
    (calls_are outer
       [
         [
           "inside";
           "between";
           "long";
           "crlf";
           "before";
           "nested in a log line";
           "after";
           "nested in a prefix";
         ];
       ]);
  p "the program's output reaches stdout byte for byte"
    (String.equal process_stdout
       (String.concat
          [
            "a line begun and finished around a nested window\n";
            incidental;
            "\nstatus: ";
            continued;
            "\nprogress\r\n";
            long_fragment;
            "\nan unended last line";
          ]));
  let stray, stray_processor = received () and next, next_processor = received () in
  Utils.add_log_processor ~prefix:"launch:" stray_processor;
  Utils.capture_stdout_logs (fun () ->
      Utils.add_log_processor ~prefix:"launch:" next_processor;
      Stdio.print_endline (!Utils.captured_log_prefix ^ "launch:late"));
  p_empty
    "a processor registered with no window open is never called, though the next window prints its \
     prefix"
    ~over:!next !stray;
  let late, late_processor = received () in
  Utils.capture_stdout_logs (fun () ->
      Utils.with_stated_config
        [ ("never_capture_stdout", "true") ]
        (fun () -> Utils.add_log_processor ~prefix:"scope:" late_processor);
      print_log "captured all along");
  let saved_prefix = !Utils.captured_log_prefix in
  let refused =
    Exn.protect
      ~finally:(fun () -> Utils.captured_log_prefix := saved_prefix)
      ~f:(fun () ->
        Utils.captured_log_prefix := "";
        match Utils.capture_stdout_logs (fun () -> ()) with
        | () -> false
        | exception Invalid_argument _ -> true)
  in
  p "a window refuses an empty log prefix, which would leave a line's start undecidable" refused;
  p "a processor registered in an open window while capture is turned off is still served"
    (calls_are late [ [ "captured all along" ] ]);
  let reopened, reopened_processor = received () in
  let launched, launched_processor = received () in
  let drained_inside = ref [] in
  let opened = ref false in
  let open_window _ =
    if not !opened then (
      opened := true;
      Utils.capture_stdout_logs (fun () ->
          Utils.add_log_processor ~prefix:"scope:" reopened_processor;
          print_log "from a processor");
      Utils.with_stated_config
        [ ("debug_log_to_stream_files", "true") ]
        (fun () ->
          Utils.routine_log_window
            ~drain:(fun () ->
              (* Still inside the window: the launch's line is collected, not yet served. *)
              drained_inside := [ List.is_empty !launched ])
            (fun () ->
              Utils.add_log_processor ~prefix:"launch:" launched_processor;
              write_tagged "launch:from a launch")))
  in
  let process_stdout =
    stdout_of (fun () ->
        Utils.capture_stdout_logs (fun () -> Utils.add_log_processor ~prefix:"scope:" open_window))
  in
  p "a window a processor opens receives its own line"
    (calls_are reopened [ [ "from a processor" ] ]);
  p "a logged launch from a processor is drained inside a window of its own"
    (List.equal Bool.equal !drained_inside [ true ]);
  p "that window serves the launch's processor its line"
    (calls_are launched [ [ "from a launch" ] ]);
  p_empty "none of their log lines reaches the process's stdout"
    ~over:(List.concat !reopened @ List.concat !launched)
    (List.filter
       (String.split_lines process_stdout)
       ~f:(String.is_substring ~substring:!Utils.captured_log_prefix))

let () =
  let leg =
    Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32)
      ~on:"windows (no ulimit, no alarm)" ()
  in
  in_leg ~leg
    "a nested window refused its pipe leaves the enclosing window to close, restore stdout and \
     serve its line" (fun label -> p label (child_holds ~fd_limit:256 "nested-setup-refused-1"));
  in_leg ~leg "a nested window refused its reader's descriptor leaves the enclosing window the same"
    (fun label -> p label (child_holds ~fd_limit:256 "nested-setup-refused-3"));
  in_leg ~leg "a window opened beside another domain's live window is refused, naming both domains"
    (fun label -> p label (child_holds "window-beside-other-window"));
  in_leg ~leg
    "a processor joining another domain's logged launch, which opens a window of its own, returns"
    (fun label -> p label (child_holds "processor-joins-launch"));
  in_leg ~leg "a logged launch beside another domain's live window is refused, naming both domains"
    (fun label -> p label (child_holds "launch-beside-other-window"));
  in_leg ~leg "a log processor registered beside another domain's live window is refused, likewise"
    (fun label -> p label (child_holds "registration-beside-other-window"))

let remove_tree = Test_utils.remove_tree

(* [f ()] run with a fresh directory below the current one as the working directory, removed
   afterwards. *)
let in_fresh_dir f =
  let parent = Stdlib.Sys.getcwd () in
  let dir = Stdlib.Filename.temp_dir ~temp_dir:parent "utils_error_paths" "" in
  Stdlib.Sys.chdir dir;
  Exn.protect
    ~finally:(fun () ->
      Stdlib.Sys.chdir parent;
      remove_tree dir)
    ~f

let is_directory d = try Stdlib.Sys.is_directory d with Sys_error _ -> false
let prefix = "utils_error_paths_prefix"

(* [Utils] joins paths with [/] on every platform. *)
let prefixed = "log_files/" ^ prefix
let log_in dir = dir ^ "/routine.log"

let required file =
  match Utils.require_artifact_dir file with () -> None | exception Sys_error msg -> Some msg

let () =
  Utils.with_stated_config [ ("build_files_prefix", prefix) ] @@ fun () ->
  in_fresh_dir (fun () ->
      let dir = Utils.log_files_dir () in
      p "the log directory is log_files/<prefix>" (String.equal dir prefixed);
      p "a missing log directory is created, with its parent"
        (is_directory "log_files" && is_directory prefixed);
      p "a writer's log directory, once created, is required without error"
        (Option.is_none (required (log_in dir))));
  in_fresh_dir (fun () ->
      Stdlib.Sys.mkdir "log_files" 0o777;
      ignore (Utils.log_files_dir () : string);
      p "a missing prefix directory is created under an existing base" (is_directory prefixed));
  in_fresh_dir (fun () ->
      Stdio.Out_channel.write_all "log_files" ~data:"";
      let answered = match Utils.log_files_dir () with dir -> Some dir | exception _ -> None in
      p "a log directory that cannot be created still answers its path"
        (Option.equal String.equal answered (Some prefixed));
      match required (log_in prefixed) with
      | None -> p "a writer requiring that directory is refused" false
      | Some msg ->
          p "a writer requiring that directory is refused" true;
          p "the refusal names the directory"
            (String.is_prefix msg ~prefix:("cannot create the artifacts directory " ^ prefixed)))
