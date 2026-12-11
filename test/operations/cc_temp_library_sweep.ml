(* gh-ocannl-1268, gh-ocannl-2710: the cc backend's first temporary-library allocation in a process
   removes the aged temporary cc libraries of processes that are gone, rather than [Utils] module
   initialization doing so.

   A cc compile removes its temporary library once it is loaded (gh-ocannl-1197). Windows refuses to
   delete a loaded DLL, so there the library of a routine alive at exit stays in the temp directory.
   Its name records its owner ([Utils.temp_library_prefix]: pid and nonce, as a kept library's does
   since gh-ocannl-1247), and [Utils.temp_library_file] sweeps the temp directory once per process,
   before its first temporary-library allocation, removing libraries whose owner is no longer
   running and that are older than [Utils.temp_library_sweep_min_age]. The library of a running
   owner stays, since that process may be between linking it and loading it; so does a fresh one,
   whose owner may be running where the sweeping process cannot see it (another PID namespace
   sharing the temp directory). A process that links [Utils] without allocating a temporary library
   -- a read-only tool, or a cc compile keeping its library in [build_files/] -- removes nothing.

   The parent plants, in a private temp directory, the temporary library of a process that is gone
   (an OS id no process can have), one of its own (a running process) -- both aged past the minimum
   age -- a fresh library of the gone process, an aged one of it named after a routine whose name is
   too long for a file name, a library whose run-id-bearing name records no owner, a file of the
   same shape as the first but without OCANNL's marker (another program's), an unrelated library,
   and entries a compile never writes under an aged departed library's name (gh-ocannl-2753): a
   directory, a symlink to an aged regular file and, off Windows, a FIFO. It then starts: - a
   no-compile child linking [Utils], which must remove nothing; - a child compiling a kept library
   ([output_dlls_in_build_directory=true]), which must remove nothing; - a first compiling child
   that compiles a routine (triggering the one-time sweep, which must remove only the aged departed
   libraries, leaving the non-regular entries), then plants another aged departed library and
   compiles a distinct second routine (proving a second temporary-library allocation in the same
   process does not re-sweep); - a second compiling child, whose first temporary-library allocation
   must remove the late departed library and -- on Windows, once aged -- every loaded library the
   first child left at exit, gated to Windows where it is not vacuous.

   Each child's verdict output goes to stderr; its judgment reaches the parent as its exit
   status. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let routine = "gh1268_sweep"
let second_routine = "gh1268_sweep_second"
let late_routine = "gh1268_late_departed"

type mode = Parent | Noop | Kept | First | Second

let mode =
  match Stdlib.Sys.argv.(1) with
  | "parent" -> Parent
  | "noop" -> Noop
  | "kept" -> Kept
  | "first" -> First
  | "second" -> Second
  | mode -> invalid_arg ("cc_temp_library_sweep: unknown mode " ^ mode)

(* No process has this OS id: past every POSIX [pid_max], and odd, which a Windows process id never
   is. *)
let departed_pid = 2147483647
let library_extension = Utils.dynamic_library_extension

let plant_temp_library ?(routine = routine) ~dir ~pid ~nonce () =
  Stdlib.Filename.basename
    (Stdlib.Filename.temp_file ~temp_dir:dir
       (Utils.temp_library_prefix ~pid ~nonce ~run_id:1 routine)
       library_extension)

(* Back-dated by an hour past the sweep's minimum age. *)
let age dir name =
  let aged = Unix.gettimeofday () -. Utils.temp_library_sweep_min_age -. 3600. in
  Unix.utimes (Stdlib.Filename.concat dir name) aged aged

let compile_and_run ~name ~scale ~bias () =
  let ctx = Context.auto () in
  let x = TDSL.range 16 in
  let s = TDSL.number (Float.of_int scale) in
  let b = TDSL.number (Float.of_int bias) in
  let%op y = (s *. x) + b in
  Train.set_materialized y.value;
  let comp = Train.forward y in
  let (ctx, compiled), cost =
    Ir.Compile_cost.with_census (fun () -> Context.compile ~name ctx comp Ir.Indexing.Empty)
  in
  let ctx = Context.run ctx compiled in
  p ("the child runs on cc (" ^ name ^ ")") (String.equal (Context.backend_name ctx) "cc");
  p
    ("the child's compile was cold (" ^ name ^ ")")
    (cost.Ir.Compile_cost.kernels_compiled > 0 && cost.Ir.Compile_cost.kernels_reused = 0);
  p_alli
    (Printf.sprintf "the child's routine computes %dx + %d (%s)" scale bias name)
    ~min:16
    (Array.to_list (Context.get_values ctx y.value))
    ~f:(fun i v -> Float.equal v (Float.of_int ((scale * i) + bias)));
  compiled

let first_child () =
  let compiled1 = compile_and_run ~name:routine ~scale:5 ~bias:2 () in
  (* Plant a freshly named, aged departed library AFTER the first temporary-library allocation, then
     compile a distinct second routine so it misses the kernel code cache and allocates a second
     temporary library. The sweep must not run again in this process. *)
  let dir = Stdlib.Filename.get_temp_dir_name () in
  let late_departed =
    plant_temp_library ~routine:late_routine ~dir ~pid:departed_pid ~nonce:"0badf00d" ()
  in
  age dir late_departed;
  let compiled2 = compile_and_run ~name:second_routine ~scale:7 ~bias:3 () in
  (* Alive at exit, so on Windows their libraries are still loaded when the process ends. *)
  ignore (Stdlib.Sys.opaque_identity (compiled1, compiled2) : Context.routine * Context.routine)

let simple_child () =
  let compiled = compile_and_run ~name:routine ~scale:5 ~bias:2 () in
  ignore (Stdlib.Sys.opaque_identity compiled : Context.routine)

let rec remove_tree path =
  match Unix.lstat path with
  | exception Unix.Unix_error _ -> ()
  | { Unix.st_kind = Unix.S_DIR; _ } -> (
      Array.iter (Stdlib.Sys.readdir path) ~f:(fun f -> remove_tree (Stdlib.Filename.concat path f));
      try Unix.rmdir path with Unix.Unix_error _ -> ())
  | _ -> ( try Stdlib.Sys.remove path with Stdlib.Sys_error _ -> ())

let parent () =
  let home = Stdlib.Sys.getcwd () in
  let exe =
    let e = Stdlib.Sys.executable_name in
    if Stdlib.Filename.is_relative e then Stdlib.Filename.concat home e else e
  in
  let make_temp_dir prefix =
    let d = Stdlib.Filename.temp_file prefix "" in
    let d = if Stdlib.Filename.is_relative d then Stdlib.Filename.concat home d else d in
    Stdlib.Sys.remove d;
    Unix.mkdir d 0o700;
    d
  in
  let dir = make_temp_dir "ocannl-gh1268-" in
  let kept_workdir = make_temp_dir "ocannl-gh1268-kept-" in
  (* By the entry's own [lstat]: a planted symlink is present whatever its target. *)
  let present name =
    match Unix.lstat (Stdlib.Filename.concat dir name) with
    | _ -> true
    | exception Unix.Unix_error _ -> false
  in
  let listing () = Stdlib.Sys.readdir dir |> Array.to_list |> List.sort ~compare:String.compare in
  let departed = plant_temp_library ~dir ~pid:departed_pid ~nonce:"0badf00d" () in
  let departed_fresh = plant_temp_library ~dir ~pid:departed_pid ~nonce:"0badf00d" () in
  let running =
    plant_temp_library ~dir ~pid:(Utils.os_process_id ()) ~nonce:(Utils.process_nonce ()) ()
  in
  (* A routine name past every file-name component limit (255 bytes), of two-byte characters placed
     so that the kernel-name cut falls inside one. *)
  let long_routine = "kernel" ^ String.concat (List.init 150 ~f:(fun _ -> "\u{e9}")) in
  let departed_long =
    plant_temp_library ~routine:long_routine ~dir ~pid:departed_pid ~nonce:"0badf00d" ()
  in
  (* Another program's file of the same shape without OCANNL's marker: the sweep must not take it,
     however stale its owner-shaped fields look. *)
  let foreign = String.chop_prefix_exn departed ~prefix:Utils.temp_library_marker in
  Stdio.Out_channel.write_all (Stdlib.Filename.concat dir foreign) ~data:foreign;
  List.iter [ departed; running; departed_long; foreign ] ~f:(age dir);
  (* A name with the run id and [temp_file]'s random suffix but neither the marker nor the owner
     fields: nothing says whose it is, so the sweep must leave it. *)
  let ownerless = routine ^ "_1a2b3c_run_id_1_4d5e6f" ^ library_extension in
  let unrelated = "unrelated" ^ library_extension in
  List.iter [ ownerless; unrelated ] ~f:(fun f ->
      Stdio.Out_channel.write_all (Stdlib.Filename.concat dir f) ~data:f);
  (* Entries under an aged departed library's name that are not regular files, each pinning a
     different part of the sweep's check. The symlink's target is aged and its own entry fresh: a
     sweep that follows it ([stat]) unlinks it. The FIFO is aged itself and [unlink] removes it: a
     sweep reading [lstat] but not requiring a regular file unlinks it. The directory is aged too,
     but [unlink] refuses a directory, so it survives either mistake and only pins that it stays.
     Where [dir]'s filesystem or this process cannot make the entry, none is planted. *)
  let plant_non_regular make =
    let name = plant_temp_library ~dir ~pid:departed_pid ~nonce:"0badf00d" () in
    let path = Stdlib.Filename.concat dir name in
    Stdlib.Sys.remove path;
    make path;
    name
  in
  let departed_dir = plant_non_regular (fun path -> Unix.mkdir path 0o700) in
  let symlink_target = "symlink-target" in
  Stdio.Out_channel.write_all (Stdlib.Filename.concat dir symlink_target) ~data:symlink_target;
  (* Whether [dir] takes the entry: a probe under a name of its own, removed at once, so the gate
     reads the host and never the fixtures the claims are about. A refusal of the capability (a
     Windows process without the symlink privilege, a filesystem without symlinks or FIFOs) closes
     the gate; any other error fails the test. *)
  let can_make make =
    let probe = Stdlib.Filename.concat dir "capability-probe" in
    match make probe with
    | () ->
        Stdlib.Sys.remove probe;
        true
    | exception Unix.Unix_error ((EACCES | EPERM | ENOSYS | EOPNOTSUPP), _, _) -> false
    | exception Unix.Unix_error _ when Sys.win32 && not (Unix.has_symlink ()) -> false
  in
  let can_symlink = can_make (Unix.symlink symlink_target) in
  let can_mkfifo = (not Sys.win32) && can_make (fun path -> Unix.mkfifo path 0o600) in
  let departed_symlink =
    if can_symlink then Some (plant_non_regular (Unix.symlink symlink_target)) else None
  in
  let departed_fifo =
    if can_mkfifo then Some (plant_non_regular (fun path -> Unix.mkfifo path 0o600)) else None
  in
  List.iter (symlink_target :: departed_dir :: Option.to_list departed_fifo) ~f:(age dir);
  let non_regular = departed_dir :: List.filter_opt [ departed_symlink; departed_fifo ] in
  let owner_of name = Utils.parse_temp_library_name name in
  p_all "the planted temporary libraries name their owners"
    [ departed; departed_fresh; running; departed_long ] ~f:(fun f -> Option.is_some (owner_of f));
  p_none "the ownerless, the unmarked and the unrelated library name no owner"
    [ ownerless; foreign; unrelated ] ~f:(fun f -> Option.is_some (owner_of f));
  p "a long routine name is cut to a whole-character prefix and a digest within the limit"
    (Option.exists (owner_of departed_long) ~f:(fun { Utils.kernel_name; _ } ->
         String.length kernel_name <= Utils.library_kernel_name_limit
         && Stdlib.String.is_valid_utf_8 kernel_name
         &&
         match String.rsplit2 kernel_name ~on:'-' with
         | Some (prefix, digest) ->
             String.length digest = 8
             && String.length prefix >= Utils.library_kernel_name_limit - 10
             && String.is_prefix long_routine ~prefix
         | None -> false));
  p "this process is seen as running" (Utils.process_alive (Utils.os_process_id ()));
  p "the departed library's process is seen as gone" (not (Utils.process_alive departed_pid));
  (* [Filename.get_temp_dir_name] reads TMPDIR on POSIX and TEMP on Windows; TMP is the other name
     Windows tools read. *)
  let temp_vars = [ "TMPDIR"; "TEMP"; "TMP" ] in
  let env =
    Array.append
      (Array.filter (Unix.environment ()) ~f:(fun kv ->
           not
             (List.exists temp_vars ~f:(fun var ->
                  String.is_prefix (String.uppercase kv) ~prefix:(var ^ "=")))))
      (Array.of_list (List.map temp_vars ~f:(fun var -> var ^ "=" ^ dir)))
  in
  let inherited_args = Array.sub Stdlib.Sys.argv ~pos:2 ~len:(Array.length Stdlib.Sys.argv - 2) in
  let run_child ?workdir ?(settings = []) child_mode =
    let overridden arg =
      List.exists settings ~f:(fun setting ->
          String.is_prefix arg ~prefix:(String.lsplit2_exn setting ~on:'=' |> fst))
    in
    let args =
      Array.concat
        [
          [| exe; child_mode |];
          Array.filter inherited_args ~f:(fun arg -> not (overridden arg));
          Array.of_list settings;
        ]
    in
    (* Flushed before the spawn, so the child cannot inherit and repeat buffered output. *)
    Stdio.Out_channel.flush Stdio.stdout;
    let spawn () =
      let pid = Unix.create_process_env exe args env Unix.stdin Unix.stderr Unix.stderr in
      match Unix.waitpid [] pid with _, Unix.WEXITED 0 -> true | _ -> false
    in
    match workdir with
    | None -> spawn ()
    | Some wd ->
        Stdlib.Sys.chdir wd;
        Exn.protect ~f:spawn ~finally:(fun () -> Stdlib.Sys.chdir home)
  in
  let planted =
    [ departed; departed_fresh; running; departed_long; ownerless; foreign; unrelated ]
    @ (symlink_target :: non_regular)
  in
  Exn.protect
    ~finally:(fun () ->
      remove_tree dir;
      remove_tree kept_workdir)
    ~f:(fun () ->
      p "a process that links Utils and compiles nothing exited cleanly" (run_child "noop");
      p_all "Utils initialization removed no temporary library" planted ~f:present;
      let config = Stdlib.Filename.concat home "ocannl_config" in
      if Stdlib.Sys.file_exists config then
        Stdio.Out_channel.write_all
          (Stdlib.Filename.concat kept_workdir "ocannl_config")
          ~data:(Stdio.In_channel.read_all config);
      p "a kept-library cc compile exited cleanly"
        (run_child ~workdir:kept_workdir
           ~settings:
             [
               "--ocannl_output_dlls_in_build_directory=true";
               "--ocannl_build_files_prefix=kept_probe";
             ]
           "kept");
      let kept_dir =
        Stdlib.Filename.concat (Stdlib.Filename.concat kept_workdir "build_files") "kept_probe"
      in
      let kept_entries =
        try Stdlib.Sys.readdir kept_dir |> Array.to_list with Stdlib.Sys_error _ -> []
      in
      p_exists "the kept-library child kept its library in build_files" kept_entries ~f:(fun f ->
          Option.exists (Utils.parse_kept_library_name f)
            ~f:(fun { Utils.kernel_name; owner_pid; _ } ->
              String.equal kernel_name routine && owner_pid <> Utils.os_process_id ()));
      p_all "a kept-library cc compile removed no temporary library" planted ~f:present;
      p "the first child compiled and ran its routines" (run_child "first");
      let after_first = listing () in
      Stdio.eprintf "temp directory after the first child (not part of the golden): %s\n%!"
        (String.concat ~sep:" " after_first);
      p_none
        "the first child's first temporary-library allocation removed the temporary libraries of a \
         process no longer running"
        [ departed; departed_long ] ~f:present;
      p "the sweep kept the temporary library of a running process" (present running);
      p "the sweep kept a gone process's library written too recently to be past loading"
        (present departed_fresh);
      p_all "the sweep left the ownerless, the unmarked and the unrelated library alone"
        [ ownerless; foreign; unrelated ] ~f:present;
      p "the sweep left a directory named like an aged departed library alone"
        (present departed_dir);
      gated ~aggregation:`Environment ~when_:can_symlink
        ~on:"a temp directory this process cannot make symlinks in"
        "the sweep left a symlink named like a departed library, pointing at an aged file, alone"
        (Option.exists departed_symlink ~f:present);
      gated ~aggregation:`Environment ~when_:can_mkfifo
        ~on:"Windows, or a temp filesystem without FIFOs"
        "the sweep left a FIFO named like an aged departed library alone"
        (Option.exists departed_fifo ~f:present);
      let is_late_departed f =
        Option.exists (owner_of f) ~f:(fun { Utils.kernel_name; owner_pid; _ } ->
            String.equal kernel_name late_routine && owner_pid = departed_pid)
      in
      let late_departed_files = List.filter after_first ~f:is_late_departed in
      p_exists "a second temporary-library allocation in the same process did not re-sweep"
        after_first ~f:is_late_departed;
      let first_child_left =
        List.filter after_first ~f:(fun f ->
            (not (List.mem planted f ~equal:String.equal))
            && Option.exists (owner_of f) ~f:(fun { Utils.owner_pid; _ } ->
                owner_pid <> departed_pid))
      in
      (* Every declared fleet-sweep box is POSIX (macOS or Linux), where a mapped library is
         unlinked at once (gh-ocannl-1197). The Windows end-to-end case is owned by the daily
         scheduled Windows CI job (gh-ocannl-2525), which sweep_owner_scan holds to running this
         test on windows-latest. *)
      let windows_ci =
        `Outside_sweep
          (Verdict.Ci_job
             {
               workflow = "ci.yml";
               job = "run";
               os = "windows-latest";
               target = "runtest";
               alias = "test/operations/runtest-cc_temp_library_sweep";
             })
      in
      gated_exists ~aggregation:windows_ci ~when_:Sys.win32
        ~on:"POSIX, which removes a loaded library at once"
        "the first child's loaded library outlived it, named after its owner" first_child_left
        ~f:(fun f ->
          Option.exists (owner_of f) ~f:(fun { Utils.kernel_name; owner_pid; _ } ->
              String.equal kernel_name routine && owner_pid <> Utils.os_process_id ()));
      List.iter first_child_left ~f:(age dir);
      p "the second child compiled and ran its routine" (run_child "second");
      p_none
        "the second child's first temporary-library allocation removed the late departed library"
        late_departed_files ~f:present;
      gated_all ~aggregation:windows_ci ~when_:Sys.win32
        ~on:"POSIX, which removes a loaded library at once"
        "the second child's first temporary-library allocation removed every library the first \
         child left"
        first_child_left ~f:(fun f -> not (present f));
      p "the running process's library survived the second child's sweep too" (present running))

let () =
  match mode with
  | Parent -> parent ()
  | Noop -> ()
  | Kept | Second -> simple_child ()
  | First -> first_child ()
