(* gh-ocannl-1462: [Utils.Artifacts_lock] across [fork] and [chdir], and the forced startup cleanup.

   gh-ocannl-1335's lock is a shared [Unix.lockf] a process takes on [<base>/<prefix>.ocannl-lock]
   when it first writes artifacts there, held by an open descriptor until it exits; a starting
   process's cleanup tries it exclusively and leaves a held directory alone. Covered here, each
   observed from a separate process (record locks never conflict within one process): - [fork]:
   POSIX does not carry record locks into a child, so a forked child that writes artifacts takes the
   lock afresh although it inherits the table of held locks -- after the process that forked it
   exits, the child alone still holds it, and once the child exits the lock is free; - [chdir]: a
   process that writes artifacts from two working directories holds both locks; -
   [force_clean_up_artifacts_on_startup]: a starting process's cleanup of a held directory leaves it
   alone, unless forced, when it empties the directory and names the holder on stderr.

   gh-ocannl-2570: that cleanup runs at a process's first write into each artifact tree, not while
   [Utils] initializes. A process that writes nothing removes nothing and creates no lock file; the
   first write into a tree empties that tree's directory and leaves the other tree alone; no later
   write cleans again, whatever appeared there since; and with [clean_up_*_on_startup] off the first
   write removes nothing. Each is observed by a child started in a directory where this process
   planted stale artifacts, which reports its observations in a file.

   ahrefs/ocannl#2639: [Utils.remove_build_files] removes nothing where this process cannot open the
   lock file, which another account's process may hold. [cc_stale_parts] has the lock itself held.

   The probes and the starting processes are this executable, re-run in a mode named by its first
   argument. Coverage of existing behavior (fork, chdir) and of the new key (force). *)

open Base
open Verdict.Claims

let exe = Stdlib.Sys.executable_name
let prefix = Stdlib.Filename.remove_extension (Stdlib.Filename.basename exe)

(* Mode [probe <lock path>]: exit 0 when an exclusive lock on the file can be taken now, 1 when a
   lock someone holds blocks it, 2 when the file cannot be opened. *)
let probe_mode path =
  match Unix.openfile path [ Unix.O_RDWR ] 0 with
  | exception Unix.Unix_error _ -> Stdlib.exit 2
  | fd -> (
      match Unix.lockf fd Unix.F_TLOCK 0 with
      | () -> Stdlib.exit 0
      | exception Unix.Unix_error _ -> Stdlib.exit 1)

let build_dir = Stdlib.Filename.concat "build_files" prefix
let log_dir = Stdlib.Filename.concat "log_files" prefix
let lock_file base = Stdlib.Filename.concat base (prefix ^ ".ocannl-lock")
let in_dir dir name = Stdlib.Sys.file_exists (Stdlib.Filename.concat dir name)
let write path = Stdio.Out_channel.write_all path ~data:"artifact\n"

(* Mode [first-write <report>], started where the parent planted [stale.c] in this executable's
   [build_files/] directory and [stale.log] in its [log_files/] one: writes two logs, then two build
   artifacts, through [Utils]'s writers, planting a marker directly between the first and the second
   write into each tree, and records what it saw as [key=bool] lines in [report]. *)
let first_write_mode report =
  let seen = ref [] in
  let observe key value = seen := (key, value) :: !seen in
  observe "init_kept_stale" (in_dir build_dir "stale.c" && in_dir log_dir "stale.log");
  observe "init_no_lock"
    (not
       (Stdlib.Sys.file_exists (lock_file "build_files")
       || Stdlib.Sys.file_exists (lock_file "log_files")));
  write (Utils.diagn_log_file "first.log");
  observe "log_write_cleaned_logs" (not (in_dir log_dir "stale.log"));
  observe "log_write_kept_build" (in_dir build_dir "stale.c");
  write (Stdlib.Filename.concat log_dir "marker.log");
  write (Utils.diagn_log_file "second.log");
  observe "second_log_write_kept"
    (List.for_all [ "first.log"; "marker.log"; "second.log" ] ~f:(in_dir log_dir));
  (* A build write as a compile's: the owner-recording artifact a kept library is. *)
  let first_build = Utils.owned_artifact_file ~run_id:1 ~extension:".c" "first" in
  write first_build;
  observe "build_write_cleaned_build" (not (in_dir build_dir "stale.c"));
  write (Stdlib.Filename.concat build_dir "marker.c");
  let second_build = Utils.owned_artifact_file ~run_id:2 ~extension:".c" "second" in
  write second_build;
  observe "second_build_write_kept"
    (List.for_all
       [ first_build; Stdlib.Filename.concat build_dir "marker.c"; second_build ]
       ~f:Stdlib.Sys.file_exists);
  observe "stale_kept_after_writes" (in_dir build_dir "stale.c" && in_dir log_dir "stale.log");
  Stdio.Out_channel.write_lines report
    (List.rev_map !seen ~f:(fun (key, value) -> key ^ "=" ^ Bool.to_string value));
  Stdlib.exit 0

let () =
  match Array.to_list Stdlib.Sys.argv with
  | _ :: "probe" :: path :: _ -> probe_mode path
  | _ :: "startup" :: _ ->
      (* The cleanup runs at the first write into a tree (gh-ocannl-2570): a starting process that
         is about to write a log. *)
      ignore (Utils.diagn_log_file "starter.log" : string);
      Stdlib.exit 0
  | _ :: "first-write" :: report :: _ -> first_write_mode report
  | _ :: "remove" :: _ ->
      Utils.remove_build_files ~f:(String.equal "stale.c");
      Stdlib.exit 0
  | _ -> ()

let wait_status pid = match snd (Unix.waitpid [] pid) with Unix.WEXITED n -> n | _ -> -1

(* Runs this executable with [args] from the original working directory, [stderr] to [err]. *)
let run_self ?(err = Unix.stderr) args =
  let pid = Unix.create_process exe (Array.of_list (exe :: args)) Unix.stdin Unix.stdout err in
  wait_status pid

let held path = run_self [ "probe"; path ] = 1
let free path = run_self [ "probe"; path ] = 0
let home = Stdlib.Sys.getcwd ()
let made_dirs = ref []

let fresh_dir tag =
  let dir =
    Stdlib.Filename.concat
      (Stdlib.Filename.get_temp_dir_name ())
      (Printf.sprintf "ocannl_%s_%d_%s" prefix (Utils.os_process_id ()) tag)
  in
  (try Stdlib.Sys.mkdir dir 0o777 with Stdlib.Sys_error _ -> ());
  made_dirs := dir :: !made_dirs;
  dir

(* Best effort: on Windows this process's own open lock descriptors keep their files. *)
let remove_tree = Test_utils.remove_tree

(* Writes an artifact from [dir] (taking its lock), returning the lock's and the artifact's
   paths. *)
let write_artifact_in dir name =
  Stdlib.Sys.chdir dir;
  let path = Utils.diagn_log_file name in
  Stdio.Out_channel.write_all path ~data:"artifact\n";
  let lock = Utils.Artifacts_lock.path "log_files" in
  Stdlib.Sys.chdir home;
  (lock, Stdlib.Filename.concat dir path)

(* Windows has no fork: there each claim is announced as skipped, keeping the golden uniform; the
   claims are written once, in a leg open where [fork] exists (gh-ocannl-1703). *)
let fork_leg = Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32) ~on:"windows" ()

let () =
  Verdict.case "fork" @@ fun () ->
  (* The fork, and the forked child's report of its pid, first forced by the first claim. *)
  let forked =
    lazy
      (let dir = fresh_dir "fork" in
       let lock = Stdlib.Filename.concat dir (Printf.sprintf "log_files/%s.ocannl-lock" prefix) in
       let ready_r, ready_w = Unix.pipe () and release_r, release_w = Unix.pipe () in
       Stdlib.flush_all ();
       match Unix.fork () with
       | 0 -> (
           (* The forking holder: takes the lock, forks, and exits at once. *)
           Unix.close ready_r;
           Unix.close release_w;
           Stdlib.Sys.chdir dir;
           ignore (Utils.diagn_log_file "holder" : string);
           match Unix.fork () with
           | 0 ->
               (* Its child: inherits the table naming the parent's lock, writes artifacts, says so,
                  and holds on until released (or until the test process is gone). *)
               ignore (Utils.diagn_log_file "child" : string);
               let pid = Printf.sprintf "%d\n" (Utils.os_process_id ()) in
               ignore (Unix.write_substring ready_w pid 0 (String.length pid) : int);
               (try ignore (Unix.read release_r (Bytes.create 1) 0 1 : int)
                with Unix.Unix_error _ -> ());
               Unix._exit 0
           | _ -> Unix._exit 0)
       | holder ->
           Unix.close ready_w;
           Unix.close release_r;
           let child_pid =
             let buf = Bytes.create 32 in
             let n = Unix.read ready_r buf 0 32 in
             Int.of_string_opt (String.strip (Bytes.To_string.sub buf ~pos:0 ~len:n))
           in
           (lock, holder, release_w, child_pid))
  in
  in_leg ~leg:fork_leg "fork: the forked child wrote its artifacts" (fun label ->
      let _, _, _, child_pid = Lazy.force forked in
      p label (Option.is_some child_pid));
  in_leg ~leg:fork_leg "fork: the forking holder exited" (fun label ->
      let _, holder, _, _ = Lazy.force forked in
      p label (wait_status holder = 0));
  in_leg ~leg:fork_leg "fork: with the forking holder gone, its child still holds the lock"
    (fun label ->
      let lock, _, _, _ = Lazy.force forked in
      p label (held lock));
  in_leg ~leg:fork_leg "fork: the holder query names the forked child" (fun label ->
      let lock, _, _, child_pid = Lazy.force forked in
      (* This process holds no lock on that file, so [F_GETLK] reports the child's. *)
      let queried =
        let fd = Unix.openfile lock [ Unix.O_RDONLY ] 0 in
        Exn.protect ~f:(fun () -> Utils.lock_holder_pid fd) ~finally:(fun () -> Unix.close fd)
      in
      p label (Option.equal Int.equal (Some queried) child_pid));
  in_leg ~leg:fork_leg "fork: once the child exits, the lock is free" (fun label ->
      let lock, _, release_w, _ = Lazy.force forked in
      Unix.close release_w;
      (* The child exits on EOF; the probe waits until its lock is gone, a bounded number of
         times. *)
      let rec settle n =
        if free lock then true
        else if n = 0 then false
        else (
          Unix.sleepf 0.05;
          settle (n - 1))
      in
      p label (settle 200))

let () =
  Verdict.case "chdir" @@ fun () ->
  let dir_a = fresh_dir "chdir_a" and dir_b = fresh_dir "chdir_b" in
  let lock_a, _ = write_artifact_in dir_a "in_a" in
  let lock_b, _ = write_artifact_in dir_b "in_b" in
  pf "chdir: the two working directories have distinct lock files"
    (not (String.equal lock_a lock_b));
  pf "chdir: the lock of the first directory is held" (held lock_a);
  pf "chdir: the lock of the second directory is held too" (held lock_b)

let () =
  Verdict.case "force" @@ fun () ->
  let dir = fresh_dir "force" in
  let _lock, artifact = write_artifact_in dir "victim.c" in
  let err_file = Stdlib.Filename.concat dir "startup.stderr" in
  (* A process of this executable starting in [dir], whose startup cleanup meets this process's
     lock. *)
  let start ~force =
    let err = Unix.openfile err_file [ Unix.O_WRONLY; Unix.O_CREAT; Unix.O_TRUNC ] 0o644 in
    Stdlib.Sys.chdir dir;
    let status =
      Exn.protect
        ~f:(fun () ->
          run_self ~err
            ([ "startup"; "--ocannl_clean_up_log_files_on_startup=true" ]
            @ if force then [ "--ocannl_force_clean_up_artifacts_on_startup=true" ] else []))
        ~finally:(fun () ->
          Stdlib.Sys.chdir home;
          Unix.close err)
    in
    (status, Stdio.In_channel.read_all err_file)
  in
  let status, _ = start ~force:false in
  pf "force: an unforced start ran" (status = 0);
  pf "force: unforced, the held directory's artifact stays" (Stdlib.Sys.file_exists artifact);
  let status, err = start ~force:true in
  pf "force: a forced start ran" (status = 0);
  pf "force: forced, the held directory's artifact is removed"
    (not (Stdlib.Sys.file_exists artifact));
  pf "force: the forced cleanup says it emptied a held directory"
    (String.is_substring err ~substring:"force_clean_up_artifacts_on_startup: emptying");
  pf "force: it names the holder where the platform can tell"
    (String.is_substring err
       ~substring:
         (if Stdlib.Sys.win32 then "holder pid unknown"
          else Printf.sprintf "held by pid %d," (Utils.os_process_id ())));
  pf "force: the lock file itself stays"
    (Stdlib.Sys.file_exists
       (Stdlib.Filename.concat dir (Printf.sprintf "log_files/%s.ocannl-lock" prefix)))

let () =
  Verdict.case "first write" @@ fun () ->
  (* A child of this executable started in a fresh directory holding stale artifacts in both trees,
     with the cleanup settings given; answers the observations it reported, [None] if it failed. *)
  let run_child ~clean tag =
    let dir = fresh_dir tag in
    List.iter [ "build_files"; "log_files" ] ~f:(fun base ->
        let base = Stdlib.Filename.concat dir base in
        Unix.mkdir base 0o777;
        Unix.mkdir (Stdlib.Filename.concat base prefix) 0o777);
    write (Stdlib.Filename.concat dir (Stdlib.Filename.concat build_dir "stale.c"));
    write (Stdlib.Filename.concat dir (Stdlib.Filename.concat log_dir "stale.log"));
    let report = Stdlib.Filename.concat dir "first_write.report" in
    let flag key = "--ocannl_" ^ key ^ "=" ^ Bool.to_string clean in
    Stdlib.Sys.chdir dir;
    let status =
      Exn.protect
        ~f:(fun () ->
          run_self
            [
              "first-write";
              report;
              flag "clean_up_build_files_on_startup";
              flag "clean_up_log_files_on_startup";
            ])
        ~finally:(fun () -> Stdlib.Sys.chdir home)
    in
    if status <> 0 then None
    else
      Some
        (List.filter_map (Stdio.In_channel.read_lines report) ~f:(fun line ->
             Option.map (String.lsplit2 line ~on:'=') ~f:(fun (key, value) ->
                 (key, String.equal value "true"))))
  in
  let observed seen key =
    Option.value ~default:false
      (Option.bind seen ~f:(fun seen -> List.Assoc.find seen key ~equal:String.equal))
  in
  let seen = run_child ~clean:true "first_write" in
  pf "first write: the child ran and reported" (Option.is_some seen);
  pf "first write: initialization removed nothing" (observed seen "init_kept_stale");
  pf "first write: initialization created no lock file" (observed seen "init_no_lock");
  pf "first write: the first log write emptied the log directory"
    (observed seen "log_write_cleaned_logs");
  pf "first write: it left the build directory alone" (observed seen "log_write_kept_build");
  pf "first write: the second log write removed nothing" (observed seen "second_log_write_kept");
  pf "first write: the first build write emptied the build directory"
    (observed seen "build_write_cleaned_build");
  pf "first write: the second build write removed nothing" (observed seen "second_build_write_kept");
  let seen = run_child ~clean:false "first_write_off" in
  pf "first write: with the cleanup off, the child ran and reported" (Option.is_some seen);
  pf "first write: with the cleanup off, the writes removed nothing"
    (observed seen "stale_kept_after_writes")

let () =
  Verdict.case "remove" @@ fun () ->
  let dir = fresh_dir "remove" in
  let in_dir = Stdlib.Filename.concat dir in
  Unix.mkdir (in_dir "build_files") 0o777;
  Unix.mkdir (in_dir build_dir) 0o777;
  let stale = in_dir (Stdlib.Filename.concat build_dir "stale.c") in
  let lock = in_dir (lock_file "build_files") in
  write stale;
  write lock;
  (* Whether the file is left by a child that removes it, under this mode of the lock file. *)
  let left mode =
    Unix.chmod lock mode;
    Stdlib.Sys.chdir dir;
    let status =
      Exn.protect
        ~f:(fun () -> run_self [ "remove"; "--ocannl_clean_up_build_files_on_startup=false" ])
        ~finally:(fun () -> Stdlib.Sys.chdir home)
    in
    Option.some_if (status = 0) (Stdlib.Sys.file_exists stale)
  in
  (* File modes bind neither Windows nor root. *)
  let leg =
    Verdict.leg ~aggregation:`Environment
      ~when_:((not Stdlib.Sys.win32) && Unix.geteuid () <> 0)
      ~on:"windows or root" ()
  in
  in_leg ~leg "remove: under a lock file it cannot open, a process removes nothing" (fun label ->
      p label (Option.equal Bool.equal (left 0o000) (Some true)));
  pf "remove: under one it can, it removes the file"
    (Option.equal Bool.equal (left 0o644) (Some false))

let () = List.iter !made_dirs ~f:remove_tree
