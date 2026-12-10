(* Error paths of [Utils] (ahrefs/ocannl#2649, audit findings FND-D1 and FND-D2, and
   ahrefs/ocannl#2754).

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

(* [f ()] with file descriptor 1 pointing at a file opened read-only, so that every write to it
   fails; descriptor 1 is restored on every path. *)
let with_unwritable_stdout f =
  Stdio.Out_channel.flush Stdio.stdout;
  let file = Stdlib.Filename.temp_file "utils_error_paths" ".txt" in
  let saved = Unix.dup Unix.stdout in
  Exn.protect
    ~finally:(fun () ->
      Unix.dup2 saved Unix.stdout;
      Unix.close saved;
      try Stdlib.Sys.remove file with Sys_error _ -> ())
    ~f:(fun () ->
      let fd = Unix.openfile file [ Unix.O_RDONLY ] 0 in
      Exn.protect ~finally:(fun () -> Unix.close fd) ~f:(fun () -> Unix.dup2 fd Unix.stdout);
      f ())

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

let failing_window ~body_raises ~process_logs =
  with_stdout_capture @@ fun () ->
  (* Not echoed: the expected reports would read as failures in a green build's output. A failed
     claim below prints them instead. *)
  Stderr_capture.capture ~echo:false (fun () ->
      with_unwritable_stdout (fun () ->
          match
            Utils.capture_stdout_logs (fun () ->
                Utils.add_log_processor ~prefix:"test" process_logs;
                Stdio.print_string "a line that is not a log line\n";
                if body_raises then failwith "the window's body failed")
          with
          | () -> false
          | exception _ -> true))

let starts_with prefix line = String.is_prefix line ~prefix

let () =
  List.iter
    [ (false, "arg succeeded"); (true, "arg failed") ]
    ~f:(fun (body_raises, path) ->
      let processor_ran = ref false in
      let raised, text =
        failing_window ~body_raises ~process_logs:(fun _ -> processor_ran := true)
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

let rec remove_tree path =
  if Stdlib.Sys.is_directory path then (
    Array.iter (Stdlib.Sys.readdir path) ~f:(fun entry ->
        remove_tree (Stdlib.Filename.concat path entry));
    Stdlib.Sys.rmdir path)
  else Stdlib.Sys.remove path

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
