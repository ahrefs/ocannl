open Base

let captured_log_prefix = ref "!@#"

type captured_log_processor = { log_processor_prefix : string; process_logs : string list -> unit }

(* A capturing window (gh-ocannl-2767): the processors registered while it is the innermost one, and
   the records of the windows nested in it, which each hands over at its close. *)
type capture_window = {
  mutable processors : captured_log_processor list;
  pipe : (int * int) option;
      (** Its pipe's device and inode, to tell whether stdout is still it. *)
  nested_records : (int, string list) Hashtbl.t;
}

(* The contract: one capture window is live per process at a time -- stdout is the process's -- and
   it belongs to the domain that opened it, whose own windows nest in it. [capture_owner] is that
   domain while its outermost window is live; [current_capture_window] is each domain's innermost
   window. A domain meeting another domain's live window, whether opening a window, launching with
   routine logging or registering a log processor, is refused loudly (gh-ocannl-2767): borrowing
   that window would neither drain its launch nor outlive it, and waiting for it can deadlock on a
   body that waits for this domain. Each window saves the one it nests in and restores it on exit,
   on every path. A registration with no window live is dropped: no window collects the lines it is
   for, and kept, it would outlive its launch's output into an unrelated window. A CUDA or HIP
   launch registers whenever routine logging is on, so refusing that would make logging without a
   window an error; without stream files, its caller owns the window. *)
let current_capture_window : capture_window option Stdlib.Domain.DLS.key =
  Stdlib.Domain.DLS.new_key (fun () -> None)

let capture_owner : int option Atomic.t = Atomic.make None
let this_domain () = (Stdlib.Domain.self () :> int)

(* [owner] is the domain one read of [capture_owner] found holding the live window, so the refusal
   and the domains it names come from the same observation. *)
let other_domains_window ~what owner =
  failwith
    (Printf.sprintf
       "Utils: %s in domain %d while domain %d's capture window is live: one capture window is \
        live per process at a time, and only its own domain may use it"
       what (this_domain ()) owner)

let refuse_other_domains_window ~what =
  match Atomic.get capture_owner with
  | Some owner when owner <> this_domain () -> other_domains_window ~what owner
  | _ -> ()

(* Takes ownership for this domain's outermost window, or refuses naming the owner it observed. A
   lost compare-and-set observes again: whoever won holds the window then, or has closed it. *)
let rec acquire_capture_ownership () =
  match Atomic.get capture_owner with
  | Some owner -> other_domains_window ~what:"a capture window opened" owner
  | None ->
      if not (Atomic.compare_and_set capture_owner None (Some (this_domain ()))) then
        acquire_capture_ownership ()

let add_log_processor ~prefix process_logs =
  match Stdlib.Domain.DLS.get current_capture_window with
  | Some window ->
      window.processors <- { log_processor_prefix = prefix; process_logs } :: window.processors
  | None -> refuse_other_domains_window ~what:"a log processor registered"

external flush_c_streams : unit -> unit = "ocannl_flush_c_streams"

let descriptor_identity fd =
  match Unix.fstat fd with
  | { st_kind = S_FIFO; st_dev; st_ino; _ } -> Some (st_dev, st_ino)
  | _ | (exception Unix.Unix_error _) -> None

(* A nested window's place in its enclosing window's pipe: written there when it opens, and filled
   with its records when it closes, so the enclosing window's processors read every line once and in
   stdout order. NUL bytes and the process's nonce keep program output from spelling it. *)
let nested_marker_head =
  lazy
    (Printf.sprintf "\000ocannl nested capture %d-%d:" (Unix.getpid ())
       (Random.State.bits (Random.State.make_self_init ())))

let nested_window_ids = Atomic.make 0

(* How far [seen], bytes that began with a NUL, are a nested window's marker: the head, its id's
   digits, a NUL and the newline. *)
let marker_progress ~head seen =
  let head_length = String.length head in
  if String.length seen <= head_length then
    if String.is_prefix head ~prefix:seen then `Partial else `Not_a_marker
  else if not (String.is_prefix seen ~prefix:head) then `Not_a_marker
  else
    let rest = String.drop_prefix seen head_length in
    let digits =
      Option.value ~default:(String.length rest)
        (String.lfindi rest ~f:(fun _ c -> not (Char.is_digit c)))
    in
    match String.drop_prefix rest digits with
    | "" -> `Partial
    | "\000" when digits > 0 -> `Partial
    | "\000\n" when digits > 0 -> `Complete (Int.of_string (String.prefix rest digits))
    | _ -> `Not_a_marker

(* Where a window's reader stands in a line of its pipe, markers apart. It reads the bytes as they
   come, in whatever pieces, so that a line split across reads or a carriage return never changes
   the program's bytes, which pass through unchanged. A nested window's records met once a line has
   begun, while it is still undecided or is a log line, wait for it, so log lines keep the order
   they began in. *)
type line_state =
  | Between_lines
      (** No byte of the next line has arrived: a marker here is delivered at once, and the end of
          the pipe here finishes nothing. *)
  | At_line_start of { started : Stdlib.Buffer.t; deferred : int list }
      (** A line's first bytes, while they are still a proper prefix of the log prefix. *)
  | In_text  (** Inside a program line. *)
  | In_log of { line : Stdlib.Buffer.t; deferred : int list }
      (** Inside a log line, its prefix consumed. *)

(* The reader's state: its line, and the bytes that may yet be a nested window's marker. A marker is
   decoded before the line sees any byte, so it leaves the line as it found it. *)
type reader_state = { line : line_state; marker : Stdlib.Buffer.t option }

let log_deferred ~logged deferred = List.iter (List.rev deferred) ~f:(fun id -> logged (`Nested id))

(* The line state after data byte [c], with program bytes added to [text] and each finished log line
   handed to [logged]. *)
let rec feed_line ~prefix ~text ~logged line c =
  match line with
  | Between_lines ->
      feed_line ~prefix ~text ~logged
        (At_line_start { started = Stdlib.Buffer.create 8; deferred = [] })
        c
  | In_log { line = log_line; deferred } ->
      if Char.equal c '\n' then (
        logged
          (`Record (String.chop_suffix_if_exists ~suffix:"\r" (Stdlib.Buffer.contents log_line)));
        log_deferred ~logged deferred;
        Between_lines)
      else (
        Stdlib.Buffer.add_char log_line c;
        line)
  | At_line_start { started; deferred } ->
      Stdlib.Buffer.add_char started c;
      let bytes = Stdlib.Buffer.contents started in
      if String.equal bytes prefix then In_log { line = Stdlib.Buffer.create 80; deferred }
      else if String.is_prefix prefix ~prefix:bytes then line
      else (
        Stdlib.Buffer.add_string text bytes;
        log_deferred ~logged deferred;
        if Char.equal c '\n' then Between_lines else In_text)
  | In_text ->
      Stdlib.Buffer.add_char text c;
      if Char.equal c '\n' then Between_lines else In_text

(* [feed_reader ~head ~prefix ~text ~logged state c]: the state after byte [c]. *)
let rec feed_reader ~head ~prefix ~text ~logged state c =
  match state.marker with
  | None ->
      if Char.equal c '\000' then (
        let seen = Stdlib.Buffer.create 64 in
        Stdlib.Buffer.add_char seen c;
        { state with marker = Some seen })
      else { state with line = feed_line ~prefix ~text ~logged state.line c }
  | Some seen -> (
      Stdlib.Buffer.add_char seen c;
      let bytes = Stdlib.Buffer.contents seen in
      match marker_progress ~head bytes with
      | `Partial -> state
      | `Complete id ->
          let line =
            match state.line with
            | Between_lines ->
                logged (`Nested id);
                Between_lines
            | In_text ->
                logged (`Nested id);
                In_text
            | At_line_start r -> At_line_start { r with deferred = id :: r.deferred }
            | In_log r -> In_log { r with deferred = id :: r.deferred }
          in
          { line; marker = None }
      | `Not_a_marker ->
          (* Its first byte is data; a marker may still start in the rest. *)
          let state =
            { line = feed_line ~prefix ~text ~logged state.line bytes.[0]; marker = None }
          in
          String.fold (String.drop_prefix bytes 1) ~init:state
            ~f:(feed_reader ~head ~prefix ~text ~logged))

(* The reader's state when its pipe ends: unfinished program bytes pass through, and an unended log
   line still counts. *)
let finish_reader ~prefix ~text ~logged state =
  let line =
    match state.marker with
    | None -> state.line
    | Some seen ->
        String.fold (Stdlib.Buffer.contents seen) ~init:state.line
          ~f:(feed_line ~prefix ~text ~logged)
  in
  match line with
  | Between_lines -> ()
  | At_line_start { started; deferred } ->
      Stdlib.Buffer.add_buffer text started;
      log_deferred ~logged deferred
  | In_text -> ()
  | In_log { line; deferred } ->
      logged (`Record (Stdlib.Buffer.contents line));
      log_deferred ~logged deferred

module Stdout_reader = struct
  let read_chunks ~head ~prefix ~emit ~logged chunks =
    let state = ref { line = Between_lines; marker = None } in
    let text = Stdlib.Buffer.create 4096 in
    let feed chunk ~len =
      for i = 0 to len - 1 do
        state := feed_reader ~head ~prefix ~text ~logged !state (Bytes.get chunk i)
      done;
      emit (Stdlib.Buffer.contents text);
      Stdlib.Buffer.clear text
    in
    chunks feed;
    finish_reader ~prefix ~text ~logged !state;
    emit (Stdlib.Buffer.contents text)
end

let capture_stdout_logs arg =
  (* Only a log line's prefix tells it from program output, and its absence the start of a line. *)
  if String.is_empty !captured_log_prefix then
    invalid_arg "Utils.capture_stdout_logs: the captured log prefix is empty";
  let enclosing = Stdlib.Domain.DLS.get current_capture_window in
  let owned = Option.is_some enclosing in
  if not owned then acquire_capture_ownership ();
  (* Once, when stdout is the enclosing window's again (or the process's): before the processors
     run, so a window one of them opens saves the restored one, which the [finally] must not
     overwrite, and so the outermost window is no longer live for them -- a processor may wait on
     another domain opening a window of its own. *)
  let restored = ref false in
  let restore () =
    if not !restored then (
      restored := true;
      Stdlib.Domain.DLS.set current_capture_window enclosing;
      if not owned then Atomic.set capture_owner None)
  in
  Exn.protect ~finally:restore ~f:(fun () ->
      Stdlib.flush Stdlib.stdout;
      flush_c_streams ();
      (* Ensure previous stdout is flushed *)
      let marker_head = Lazy.force nested_marker_head in
      let handoff =
        match enclosing with
        | Some outer
          when Option.is_some outer.pipe
               && Option.equal
                    (fun (d, i) (d', i') -> d = d' && i = i')
                    outer.pipe (descriptor_identity Unix.stdout) ->
            let id = Atomic.fetch_and_add nested_window_ids 1 in
            let marker = marker_head ^ Int.to_string id ^ "\000\n" in
            ignore (Unix.write_substring Unix.stdout marker 0 (String.length marker) : int);
            Some (outer, id)
        | _ -> None
      in
      (* Every descriptor taken so far is closed, and stdout restored once redirected, when a later
         step fails: a duplicate of the enclosing window's pipe left open would keep that window's
         reader from its end of file. *)
      let taken = ref [] in
      let stdout_saved = ref None in
      let set_up f =
        try f ()
        with exn ->
          let backtrace = Stdlib.Printexc.get_raw_backtrace () in
          Option.iter !stdout_saved ~f:(fun saved ->
              try Unix.dup2 saved Unix.stdout with Unix.Unix_error _ -> ());
          List.iter !taken ~f:(fun fd -> try Unix.close fd with Unix.Unix_error _ -> ());
          Stdlib.Printexc.raise_with_backtrace exn backtrace
      in
      let take fd =
        taken := fd :: !taken;
        fd
      in
      let original_stdout_fd = set_up (fun () -> take (Unix.dup Unix.stdout)) in
      let pipe_read_fd, pipe_write_fd =
        set_up (fun () ->
            let read_end, write_end = Unix.pipe ~cloexec:true () in
            (take read_end, take write_end))
      in
      (* The reader's own duplicate of the original stdout, for immediate passthrough. Made here,
         before the reader is spawned: the reader made it itself, so when [arg] returned before the
         reader had run, [original_stdout_fd] was already closed, the [dup] failed with [EBADF] and
         the window lost every line it caught (gh-ocannl-1636). *)
      let orig_out_fd = set_up (fun () -> take (Unix.dup ~cloexec:true original_stdout_fd)) in
      set_up (fun () ->
          Unix.dup2 pipe_write_fd Unix.stdout;
          stdout_saved := Some original_stdout_fd);

      (* pipe_write_fd is now the new Stdlib.stdout, do not close it in parent until done. *)
      (* The reader domain will close pipe_read_fd. *)
      let collected_logs_ref = ref [] in
      let reader_domain_failed = Atomic.make false in

      let reader_domain_logic () =
        let orig_out = Unix.out_channel_of_descr orig_out_fd in
        let logged entry = collected_logs_ref := entry :: !collected_logs_ref in
        let prefix = !captured_log_prefix in
        let chunk = Bytes.create 65536 in
        let rec read_all feed =
          match Unix.read pipe_read_fd chunk 0 (Bytes.length chunk) with
          | 0 -> ()
          | len ->
              feed chunk ~len;
              read_all feed
          | exception Unix.Unix_error (EINTR, _, _) -> read_all feed
        in
        (* Forward each read immediately, including the final held bytes. Closing the channel alone
           would hide a failed write at EOF. *)
        let emit text =
          Stdlib.output_string orig_out text;
          Stdlib.flush orig_out
        in
        try
          Stdout_reader.read_chunks ~head:marker_head ~prefix ~emit ~logged read_all;
          (* Normal termination of the reader: both descriptors are closed here, or each window
             leaks two -- one per logged launch under [routine_log_window] (gh-ocannl-1636). *)
          Stdlib.close_out_noerr orig_out;
          Unix.close pipe_read_fd
        with exn ->
          Stdlib.close_out_noerr orig_out;
          Atomic.set reader_domain_failed true;
          Stdio.eprintf "Exception in stdout reader domain: %s\nBacktrace:\n%s\n%!"
            (Exn.to_string exn)
            (Stdlib.Printexc.get_backtrace ());
          (try Unix.close pipe_read_fd with Unix.Unix_error _ -> ());
          Stdlib.Printexc.raise_with_backtrace exn (Stdlib.Printexc.get_raw_backtrace ())
      in

      let window =
        {
          processors = [];
          pipe = descriptor_identity pipe_write_fd;
          nested_records = Hashtbl.create (module Int);
        }
      in
      let process_captured_logs () =
        (* Stdout is the enclosing window's again (or the process's), so a window a processor opens
           nests in that one, not in this closed window. *)
        restore ();
        if not (Atomic.get reader_domain_failed) then (
          let captured_output =
            List.concat_map (List.rev !collected_logs_ref) ~f:(function
              | `Record logline -> [ logline ]
              | `Nested id -> Option.value (Hashtbl.find window.nested_records id) ~default:[])
          in
          Option.iter handoff ~f:(fun (outer, id) ->
              Hashtbl.set outer.nested_records ~key:id ~data:captured_output);
          (* Every processor runs before the first failure is raised: these lines are read once. *)
          let first_failure = ref None in
          List.iter (List.rev window.processors) ~f:(fun { log_processor_prefix; process_logs } ->
              try
                process_logs
                @@ List.filter_map captured_output
                     ~f:(String.chop_prefix ~prefix:log_processor_prefix)
              with exn ->
                if Option.is_none !first_failure then
                  first_failure := Some (exn, Stdlib.Printexc.get_raw_backtrace ()));
          Option.iter !first_failure ~f:(fun (exn, backtrace) ->
              Stdlib.Printexc.raise_with_backtrace exn backtrace))
      in
      let reader_domain = set_up (fun () -> Domain.spawn reader_domain_logic) in
      Stdlib.Domain.DLS.set current_capture_window (Some window);

      let result =
        try arg ()
        with exn ->
          (* Ensure cleanup even if arg() fails *)
          Stdlib.flush Stdlib.stdout;
          flush_c_streams ();
          (* Flush to pipe_write_fd *)
          Unix.close pipe_write_fd;
          (* Signal EOF to reader domain *)
          (* Restore stdout before waiting for the reader domain so that the write end of the pipe is
           effectively closed (both the explicit [pipe_write_fd] descriptor above _and_ the
           descriptor 1 obtained via [dup2] earlier). Otherwise the reader domain would never see an
           EOF and [Domain.join] would block indefinitely. *)
          Unix.dup2 original_stdout_fd Unix.stdout;
          (* Restore stdout *)
          Unix.close original_stdout_fd;

          (* Now that all write descriptors for the pipe are closed, we can wait for the reader
             domain to finish. *)
          (try Domain.join reader_domain
           with e ->
             Stdio.eprintf "Exception while joining reader domain (arg failed): %s\n%!"
               (Exn.to_string e));

          process_captured_logs ();
          Stdlib.Printexc.raise_with_backtrace exn (Stdlib.Printexc.get_raw_backtrace ())
      in

      (* Normal path: arg() completed successfully *)
      Stdlib.flush Stdlib.stdout;
      flush_c_streams ();
      (* Flush to pipe_write_fd *)
      Unix.close pipe_write_fd;

      (* Signal EOF to reader domain *)

      (* Restore stdout before waiting for the reader domain so that the write end of the pipe is
         effectively closed and the reader can finish properly. *)
      Unix.dup2 original_stdout_fd Unix.stdout;
      (* Restore stdout *)
      Unix.close original_stdout_fd;

      (try Domain.join reader_domain
       with e ->
         Stdio.eprintf "Exception while joining reader domain (arg succeeded): %s\n%!"
           (Exn.to_string e);
         if Atomic.get reader_domain_failed then
           Stdlib.Printexc.raise_with_backtrace e (Stdlib.Printexc.get_raw_backtrace ()));

      process_captured_logs ();
      result)

let routine_log_window ~to_stream_files ~capture ~drain launch =
  if Option.is_some (Stdlib.Domain.DLS.get current_capture_window) then launch ()
  else (
    refuse_other_domains_window ~what:"a logged launch";
    if not (to_stream_files ()) then launch ()
    else
      capture (fun () ->
          launch ();
          drain ()))
