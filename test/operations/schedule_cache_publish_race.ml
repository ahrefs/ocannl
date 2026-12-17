(* gh-ocannl-2797: [Schedule_cache.publish] decides "is a pin already there?" and commits under one
   write lock, so of two processes that both finished searching before either published, the first
   to publish stays every later reader's answer.

   The hazard is a window between the read and the commit: two writers that both read "absent" there
   both commit, the second over the first. The first writer child pauses at every cache-open after
   its first one -- that is, inside the window, should one exist -- and announces it; the second
   writer child then publishes in full; the first is released. With the read and the commit under
   one lock there is no second cache-open and nothing to pause at: the first writer commits, and the
   second finds its entry and keeps it, recording an admitted lookup, never a committed store. The
   negative control is the defect: [publish] as an unlocked [lookup] followed by a [store] reaches
   the pause, both writers commit, and this test exits 1.

   Every wait is bounded in monotonic seconds, so a child that stops making progress fails instead
   of hanging the test. *)

open Base
module FI = Ir.Resource_fault_injection
module SC = Ir.Schedule_cache
open Verdict.Claims
module Cache_plant = Test_utils.Cache_plant

let cache_dir = "autotune_cache_publish_race"
let key = Some "pinned-routine"
let first_mode = "--first-writer-child"
let second_mode = "--second-writer-child"
let marker name = Stdlib.Filename.concat cache_dir ("rendezvous-" ^ name)

let entry backend =
  Cache_plant.entry ~backend ~source_digest:"gh2797-source" ~best_ms:1. ~baseline_ms:2. ()

let clean_dir () =
  if Stdlib.Sys.file_exists cache_dir && Stdlib.Sys.is_directory cache_dir then (
    Array.iter (Stdlib.Sys.readdir cache_dir) ~f:(fun name ->
        Stdlib.Sys.remove (Stdlib.Filename.concat cache_dir name));
    Stdlib.Sys.rmdir cache_dir)

let touch name = Stdio.Out_channel.write_all (marker name) ~data:"ready\n"
let since counter = Mtime.Span.to_float_ns (Mtime_clock.count counter) /. 1e9

let await ?(seconds = 10.) predicate =
  let started = Mtime_clock.counter () in
  let rec loop () =
    if predicate () then true
    else if Float.(since started > seconds) then false
    else (
      Unix.sleepf 0.002;
      loop ())
  in
  loop ()

let await_marker ?seconds name = await ?seconds (fun () -> Stdlib.Sys.file_exists (marker name))

(* A child's verdict, as its exit code: 0 for the outcome the protocol expects of it. *)
let publish_as ~backend ~on_open =
  let opens = ref 0 in
  let result, ios =
    SC.recording_cache_io (fun () ->
        FI.with_callback
          (fun point ->
            if FI.equal_point point FI.Schedule_cache_before_lock then (
              Int.incr opens;
              on_open !opens))
          ~f:(fun () -> SC.publish ~dir:cache_dir ~key ~keep:(fun _ -> true) (entry backend)))
  in
  let committed =
    List.count ios ~f:(fun (io : SC.cache_io) ->
        Option.is_none io.refusal && match io.op with SC.Store -> true | SC.Lookup -> false)
  in
  (result, committed)

let first_writer () =
  let result, committed =
    publish_as ~backend:"first" ~on_open:(fun n ->
        (* A second cache-open is a window between the read and the commit: hold it there. *)
        if n >= 2 then (
          touch "first-in-window";
          if not (await_marker "first-release") then Stdlib.exit 2))
  in
  touch "first-done";
  Stdlib.exit
    (match result with SC.Published when committed = 1 -> 0 | SC.Kept_existing _ -> 4 | _ -> 3)

let second_writer () =
  let result, committed = publish_as ~backend:"second" ~on_open:(fun _ -> ()) in
  Stdlib.exit
    (match result with
    | SC.Kept_existing kept when committed = 0 && String.equal kept.SC.backend "first" -> 0
    | SC.Published -> 4
    | SC.Kept_existing _ | SC.Not_published _ -> 3)

let () =
  match Array.to_list Stdlib.Sys.argv with
  | _ :: mode :: _ when String.equal mode first_mode -> first_writer ()
  | _ :: mode :: _ when String.equal mode second_mode -> second_writer ()
  | _ -> ()

type child = { pid : int; mutable status : Unix.process_status option }

let spawn mode =
  let exe = Stdlib.Sys.executable_name in
  let pid = Unix.create_process exe [| exe; mode |] Unix.stdin Unix.stdout Unix.stderr in
  { pid; status = None }

let poll_child child =
  match child.status with
  | Some _ -> true
  | None ->
      let waited, status = Unix.waitpid [ Unix.WNOHANG ] child.pid in
      if waited = 0 then false
      else (
        child.status <- Some status;
        true)

let reap child =
  ignore (await (fun () -> poll_child child) : bool);
  child.status

let terminate child =
  if not (poll_child child) then (
    (try Unix.kill child.pid Stdlib.Sys.sigkill with Unix.Unix_error _ -> ());
    ignore (reap child : Unix.process_status option))

let exit_code child =
  match reap child with Some (Unix.WEXITED n) -> Some n | Some _ | None -> None

let () =
  clean_dir ();
  Stdlib.Sys.mkdir cache_dir 0o755;
  (* An initialized directory: a read of one without its lock file takes no lock, and so would open
     no window to pause at. *)
  SC.store ~dir:cache_dir ~key:(Some "unrelated") (entry "unrelated");
  let first = spawn first_mode in
  let second = ref None in
  Exn.protect
    ~finally:(fun () ->
      Option.iter !second ~f:terminate;
      terminate first;
      clean_dir ())
    ~f:(fun () ->
      (* The first writer either finishes or holds a window open between its read and its commit. *)
      p "the first writer settles: done, or paused between its read and its commit"
        (await (fun () ->
             Stdlib.Sys.file_exists (marker "first-done")
             || Stdlib.Sys.file_exists (marker "first-in-window")));
      p "no window opens between the first writer's read and its commit"
        (not (Stdlib.Sys.file_exists (marker "first-in-window")));
      let s = spawn second_mode in
      second := Some s;
      let second_code = exit_code s in
      touch "first-release";
      let first_code = exit_code first in
      p "the first writer published its entry, one committed store"
        (Option.equal Int.equal first_code (Some 0));
      p "the second writer kept the first's entry, recording no committed store"
        (Option.equal Int.equal second_code (Some 0));
      p "the first writer's entry is every later reader's answer"
        (match SC.lookup ~dir:cache_dir ~key with
        | Some value -> String.equal value.SC.backend "first"
        | None -> false))
