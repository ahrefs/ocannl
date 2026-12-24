open Base

(* gh-ocannl-1440: completed backend compiles on this domain -- each code generation a [Context]
   compile completes, and each device compile a backend defers to link time (Metal's: a code value's
   first link on a device, which compiles its kernels or takes them from the kernel code cache,
   gh-ocannl-1605) -- the work a relink of retained code skips. Read through
   [Context.backend_compiles]. *)
let count_backend_compile, backend_compiles =
  let key = Stdlib.Domain.DLS.new_key (fun () -> ref 0) in
  ((fun () -> Int.incr (Stdlib.Domain.DLS.get key)), fun () -> !(Stdlib.Domain.DLS.get key))

include Config
open Config.For_debug

(* Originally from the library core.filename_base. *)
let filename_concat p1 p2 =
  if String.is_empty p1 then
    invalid_arg
    @@ "Utils.filename_concat called with an empty string as its first argument, second argument: "
    ^ p2;
  let rec collapse_trailing s =
    match String.rsplit2 s ~on:'/' with
    | Some ("", ("." | "")) -> ""
    | Some (s, ("." | "")) -> collapse_trailing s
    | None | Some _ -> s
  in
  let rec collapse_leading s =
    match String.lsplit2 s ~on:'/' with
    | Some (("." | ""), s) -> collapse_leading s
    | Some _ | None -> s
  in
  collapse_trailing p1 ^ "/" ^ collapse_leading p2

let clean_filename fname =
  let fname = String.strip fname in
  let fname =
    (* Beyond the path separators, the rest of the set Windows reserves: a routine named after a
       diagnostic can carry any of them (gh-ocannl-481's "... unit count > 1" reached [open_out] as
       a filename and killed the test process on Windows with [Invalid argument], while passing on
       POSIX where only '/' is special). Replaced on every platform rather than under [Sys.win32],
       so that a debug artifact has one name everywhere and a rule naming it cannot be
       platform-dependent. *)
    String.map
      ~f:(fun c ->
        if
          List.exists ~f:(equal_char c) [ '/'; '\\'; ':'; '<'; '>'; '"'; '|'; '?'; '*' ]
          || Char.to_int c < 0x20
        then '-'
        else c)
      fname
  in
  (* Reject bare "."/".." (and the empty string): otherwise filename_concat "build_files" cleaned
     can resolve to build_files/.. and the artifact cleanup (clean_up_build_files_on_startup=true)
     would recursively delete the parent directory. *)
  match fname with
  | "" | "." | ".." -> "_"
  | _ -> fname

(* Concurrently running programs (e.g. dune tests) share the working directory, so a flat
   [build_files/] (or [log_files/]) would race on same-named artifacts. Unless overridden by
   [build_files_prefix], every process gets its own subdirectory derived from the executable name;
   the sentinel value "." restores the flat legacy layout. *)
let artifacts_subdir () =
  match get_global_arg ~default:"" ~arg_name:"build_files_prefix" with
  | "" ->
      Some
        (clean_filename @@ Stdlib.Filename.remove_extension
        @@ Stdlib.Filename.basename Stdlib.Sys.executable_name)
  | "." -> None
  | prefix -> Some (clean_filename prefix)

let is_directory d = try Stdlib.Sys.is_directory d with Stdlib.Sys_error _ -> false

(* The artifact tree [base]'s directory in the [scope] an {!artifacts_subdir} answer names,
   [base/<prefix>] (or [base] itself under the flat layout), as a path only: nothing is created,
   locked or removed. The functions below take the scope resolved once, so that a caller that
   resolved a path earlier -- the debug runtime, at initialization -- prepares that path's directory
   even after a stated [build_files_prefix] moved this process's current one. *)
let artifacts_dir_path ~scope base =
  match scope with None -> base | Some p -> filename_concat base p

(** [artifact_lookup base fname] is where the artifact [fname] of the tree [base] is, computed and
    nothing more: the path {!build_file} and {!diagn_log_file} answer for it, without their
    preparation for a write. A read-only caller -- a lookup that names an artifact for another
    program, or resolves one it may never write -- uses this, so it creates, locks and deletes
    nothing (gh-ocannl-2570). *)
let artifact_lookup base fname =
  filename_concat (artifacts_dir_path ~scope:(artifacts_subdir ()) base) @@ clean_filename fname

(* Creates [base], then its directory for this process, when missing. Best effort: a failed [mkdir]
   is ignored. It tolerates mkdir races between concurrently running tests, and a caller that only
   needs the path must not fail on it. A writer meets the failure as the [Sys_error] of its own
   open, or, when it cannot see one, through {!require_artifact_dir}. The checks are explicit: an
   [assert] here would be skipped, and nothing created, under [-noassert]. *)
let ensure_artifacts_dir ~scope base =
  let dir = artifacts_dir_path ~scope base in
  let ensure d =
    if not (is_directory d) then try Stdlib.Sys.mkdir d 0o777 with Stdlib.Sys_error _ -> ()
  in
  ensure base;
  ensure dir;
  dir

let require_artifact_dir file =
  let dir = Stdlib.Filename.dirname file in
  if not (is_directory dir) then
    raise
      (Stdlib.Sys_error
         ("cannot create the artifacts directory " ^ dir ^ " that " ^ file
        ^ " is to be written in: a path along it is not a directory, or not writable"))

let os_process_id = Atomic_file.os_process_id

(* Concurrently running processes of one executable share its artifact subdirectories, and each
   process empties them just before it first writes there ([remove_scoped_artifacts_dir] below,
   gh-ocannl-2570). So a process that writes into one first takes a SHARED advisory lock on a lock
   file beside it, held until the process ends, and the cleanup -- which comes before that -- tries
   the lock EXCLUSIVELY, without waiting, for its own duration. When that fails a sibling is
   running, and the cleanup removes only the artifacts whose names record an owner that is gone
   (gh-ocannl-1335). The operating system releases a lock when its process ends, killed or not, so a
   crashed sibling never holds a later cleanup back -- which is why this is a lock and not a marker
   file.

   The lock file sits beside the subdirectory, [build_files/<prefix>.ocannl-lock], not in it, so
   nothing that lists or empties the subdirectory meets it; under the flat layout it is
   [build_files/.ocannl-lock], which the cleanup skips by its suffix. POSIX drops a process's lock
   on a file when ANY descriptor of that file is closed, so the descriptor stays open for the life
   of the process and nothing else opens the file. *)
module Artifacts_lock = struct
  let suffix = ".ocannl-lock"

  (* Absolute, so that a process that changes its working directory between writes holds the lock of
     each directory it writes in, not only the first one's. *)
  let path_in ~scope base =
    let path =
      match scope with
      | Some p -> filename_concat base (p ^ suffix)
      | None -> filename_concat base suffix
    in
    if Stdlib.Filename.is_relative path then Stdlib.Filename.concat (Stdlib.Sys.getcwd ()) path
    else path

  let path base = path_in ~scope:(artifacts_subdir ()) base

  (* World-writable before the umask: every account that writes artifacts here needs to open it. *)
  let open_ ~scope base =
    Unix.openfile (path_in ~scope base) [ Unix.O_RDWR; Unix.O_CREAT; Unix.O_CLOEXEC ] 0o666

  (* Best effort: where the lock cannot be taken (a file system without locks) the process goes
     unprotected, as every process did before gh-ocannl-1335. Blocking: a sibling about to write
     holds the lock exclusively only while it empties the directory, and what this process is about
     to write there must not land in the middle of that. The descriptors are kept, not just the
     fact: an unreachable descriptor would be free to close. *)
  let hold =
    let mutex = Stdlib.Mutex.create () in
    let holds : (string, Unix.file_descr option) Hashtbl.t = Hashtbl.create (module String) in
    fun ~scope base ->
      (* With this process's id: POSIX does not carry record locks across [fork], so a forked child,
         inheriting the table, takes the lock afresh. *)
      let key = Printf.sprintf "%d:%s" (os_process_id ()) (path_in ~scope base) in
      Stdlib.Mutex.protect mutex (fun () ->
          if not (Hashtbl.mem holds key) then
            let fd =
              try
                let fd =
                  (* A shared lock needs only read access: an account that cannot write another's
                     lock file still holds it. *)
                  try open_ ~scope base
                  with Unix.Unix_error ((Unix.EACCES | Unix.EPERM), _, _) ->
                    Unix.openfile (path_in ~scope base) [ Unix.O_RDONLY; Unix.O_CLOEXEC ] 0
                in
                try
                  Unix.lockf fd Unix.F_RLOCK 0;
                  Some fd
                with Unix.Unix_error _ ->
                  Unix.close fd;
                  None
              with Unix.Unix_error _ -> None
            in
            Hashtbl.set holds ~key ~data:fd)
end

(** The file extension of a dynamically loaded library on this platform. *)
let dynamic_library_extension = if Sys.win32 then ".dll" else ".so"

external lock_holder_pid : Unix.file_descr -> int = "ocannl_lock_holder_pid"
(** The OS id of a process holding a lock on the descriptor's file that would block an exclusive
    one, by [fcntl(F_GETLK)]: [0] when none does, [-1] when it cannot tell (Windows, or an error).
    With several shared holders it names one of them. *)

external process_alive : int -> bool = "ocannl_process_alive"
(** Whether a process with the given OS id is running now; one that exists but cannot be queried
    counts as running. *)

(** A random token drawn once per process, which tells apart two processes that report the same OS
    id: processes in different PID namespaces (containers) or on different hosts sharing a checkout,
    or a process reusing the id of one that is gone. *)
let process_nonce =
  let nonce =
    lazy
      (let state = Stdlib.Random.State.make_self_init () in
       Printf.sprintf "%04x%04x"
         (Stdlib.Random.State.bits state land 0xffff)
         (Stdlib.Random.State.bits state land 0xffff))
  in
  fun () -> Lazy.force nonce

(** A routine label has no length limit. Leave room in the filename for extensions, cc ownership
    fields and compiler-generated suffixes, and in Windows' MAX_PATH for the enclosing directory. *)
let library_kernel_name_limit = 64

let shortened_kernel_name ~separator ~digest_length ~original name =
  let digest = String.prefix (Stdlib.Digest.to_hex (Stdlib.Digest.string original)) digest_length in
  Atomic_file.digest_tailed_prefix ~budget:library_kernel_name_limit ~separator ~digest name

(** [library_kernel_name base_name] is the kernel name such a file name carries:
    {!clean_filename}[ base_name] when it fits in {!library_kernel_name_limit} bytes; otherwise a
    prefix of it cut at a UTF-8 character boundary, then ['-'] and 8 hex digits of the whole name's
    digest, within the same limit. The digest keeps apart two long names sharing their opening
    bytes, so that a reader matching artifacts by kernel name never takes one routine's for
    another's. *)
let library_kernel_name base_name =
  let name = clean_filename base_name in
  if String.length name <= library_kernel_name_limit then name
  else shortened_kernel_name ~separator:'-' ~digest_length:8 ~original:name name

let routine_artifact_stem name =
  (* Shared paths depend on the stem alone, so reserve its separator and use a wider digest. Owned
     paths also carry a process id, nonce and run id. *)
  let separator = '~' in
  if String.length name <= library_kernel_name_limit && not (String.contains name separator) then
    name
  else shortened_kernel_name ~separator ~digest_length:16 ~original:name (clean_filename name)

let routine_artifact_name ?(suffix = "") ~extension name =
  clean_filename (routine_artifact_stem name ^ suffix ^ extension)

let routine_artifact_lookup ?suffix ~extension name =
  artifact_lookup "build_files" (routine_artifact_name ?suffix ~extension name)

let log_file_lookup fname = artifact_lookup "log_files" fname

let maybe_print_routine_artifact () =
  if Array.exists Stdlib.Sys.argv ~f:(String.equal "--print-routine-artifact") then (
    let suffix = ref "" in
    let ext = ref None in
    let routine = ref None in
    let rec parse = function
      | [] -> ()
      | "--print-routine-artifact" :: rest -> parse rest
      | "--routine" :: v :: rest ->
          routine := Some v;
          parse rest
      | "--suffix" :: v :: rest ->
          suffix := v;
          parse rest
      | "--ext" :: v :: rest ->
          ext := Some v;
          parse rest
      | arg :: rest when cmdline_arg_is_config_key arg -> parse rest
      | arg :: _ ->
          invalid_arg
            (Printf.sprintf
               "Utils.maybe_print_routine_artifact: unknown argument %S (expected --routine <name> \
                [--suffix <s>] --ext <ext>)"
               arg)
    in
    parse (List.tl_exn (Array.to_list Stdlib.Sys.argv));
    let routine =
      Option.value_exn ~message:"Utils.maybe_print_routine_artifact: missing --routine" !routine
    in
    let extension =
      Option.value_exn ~message:"Utils.maybe_print_routine_artifact: missing --ext" !ext
    in
    Stdio.print_endline (routine_artifact_lookup ~suffix:!suffix ~extension routine);
    Stdlib.exit 0)

(** [owned_artifact_name ~pid ~nonce ~run_id ~extension base_name] is the file name of an artifact
    of the kernel [base_name]'s compile [run_id] that the process [pid] (with {!process_nonce}
    [nonce]) keeps in {!build_files_dir}. The pid and the nonce keep apart the processes that share
    that directory -- concurrently running ones of one executable, and those in other PID namespaces
    -- and the pid is what the artifact cleanup asks about; the run id keeps the compiles of one
    process apart. *)
let owned_artifact_name ~pid ~nonce ~run_id ~extension base_name =
  Printf.sprintf "%s_pid%d_n%s_run%d%s" (library_kernel_name base_name) pid nonce run_id extension

(** [kept_library_name ~pid ~nonce ~run_id base_name] is the {!owned_artifact_name} of the library
    the process keeps under [output_dlls_in_build_directory] (gh-ocannl-1247) or
    [output_debug_files_in_build_directory] (gh-ocannl-1335). {!parse_kept_library_name} inverts it.
*)
let kept_library_name ~pid ~nonce ~run_id base_name =
  owned_artifact_name ~pid ~nonce ~run_id ~extension:dynamic_library_extension base_name

type kept_library = {
  kernel_name : string;
  owner_pid : int;
  owner_nonce : string;
  library_run_id : int;
}
(** The owner and the compile a library's file name records: a kept library's
    ([parse_kept_library_name]) or a temporary one's ([parse_temp_library_name]). *)

(** [temp_library_prefix ~pid ~nonce ~run_id base_name] is the [Filename.temp_file] prefix of the
    temporary library that the process [pid] (with {!process_nonce} [nonce]) names for its compile
    [run_id] of the kernel [base_name], and removes once it is loaded (gh-ocannl-1197). Like a kept
    library's name, it records the owner, because Windows refuses to delete a loaded DLL: a library
    whose routine is alive at exit stays in the temp directory, and a later process's first
    temporary-library allocation removes it once the owner is gone (gh-ocannl-1268, gh-ocannl-2710).
    The run id keeps the path unique within the process even after the file is gone, and
    [temp_file]'s random suffix keeps the name unpredictable. [parse_temp_library_name] inverts the
    name.

    The temp directory is shared with every other program, so the name opens with
    {!temp_library_marker}, which the sweep requires: an owner-shaped name another program chose is
    never taken for OCANNL's. The kernel name is {!library_kernel_name}'s. *)
let temp_library_marker = "ocannl_cc_"

let temp_library_prefix ~pid ~nonce ~run_id base_name =
  Printf.sprintf "%s%s_pid%d_n%s_run_id_%d_" temp_library_marker (library_kernel_name base_name) pid
    nonce run_id

(** How old, in seconds since its last write, a temporary library of a process that is gone must be
    before a sweep removes it (gh-ocannl-1268). Liveness alone cannot protect a library whose owner
    is invisible to this process -- one in another PID namespace sharing the temp directory, which
    may even report this process's own OS id -- and such a library is at risk only between its
    compiler finishing and its [dlopen]. An hour is far past that window, macOS's first-load malware
    scan of a fresh library included, while a Windows leftover still goes at a later process's first
    temporary-library allocation. *)
let temp_library_sweep_min_age = 3600.

(** [parse_kept_library_name fname] inverts {!kept_library_name} on a file name, and
    [parse_temp_library_name fname] reads the owner and the compile from the name of a temporary
    library that {!temp_library_prefix} named; each is [None] for any other file name. Only
    libraries are read so, never an owned source copy: the informational debug source of a routine
    whose NAME is owner-shaped would otherwise pass for another process's. The two shapes are
    disjoint: a kept name ends in [_run<N>], a temporary one in [temp_file]'s hex suffix. Fields are
    read from the right, so a kernel name may itself contain underscores and field-like words. *)
let parse_kept_library_name, parse_temp_library_name =
  let number s =
    if (not (String.is_empty s)) && String.for_all s ~f:Char.is_digit then Int.of_string_opt s
    else None
  in
  let hex s =
    if
      (not (String.is_empty s))
      && String.for_all s ~f:(fun c -> Char.is_digit c || Char.between c ~low:'a' ~high:'f')
    then Some s
    else None
  in
  let field ~prefix ~f s = Option.bind (String.chop_prefix s ~prefix) ~f in
  (* [<kernel>_pid<P>_n<nonce>], the owner part every name shares. *)
  let owner ~library_run_id owner =
    match String.rsplit2 owner ~on:'_' with
    | None -> None
    | Some (rest, nonce) -> (
        match String.rsplit2 rest ~on:'_' with
        | Some (kernel, pid) when not (String.is_empty kernel) -> (
            match (field ~prefix:"pid" ~f:number pid, field ~prefix:"n" ~f:hex nonce) with
            | Some owner_pid, Some owner_nonce ->
                Some { kernel_name = kernel; owner_pid; owner_nonce; library_run_id }
            | _ -> None)
        | Some _ | None -> None)
  in
  let owned_stem stem =
    Option.bind (String.rsplit2 stem ~on:'_') ~f:(fun (rest, run) ->
        Option.bind (field ~prefix:"run" ~f:number run) ~f:(fun library_run_id ->
            owner ~library_run_id rest))
  in
  let kept fname : kept_library option =
    Option.bind (String.chop_suffix fname ~suffix:dynamic_library_extension) ~f:owned_stem
  in
  let temp fname : kept_library option =
    Option.bind (String.chop_prefix fname ~prefix:temp_library_marker) ~f:(fun name ->
        String.chop_suffix name ~suffix:dynamic_library_extension)
    |> Option.bind ~f:(fun stem ->
        Option.bind (String.rsplit2 stem ~on:'_') ~f:(fun (rest, random) ->
            Option.bind (hex random) ~f:(fun _ ->
                Option.bind (String.rsplit2 rest ~on:'_') ~f:(fun (rest, run) ->
                    Option.bind (number run) ~f:(fun library_run_id ->
                        Option.bind
                          (String.chop_suffix rest ~suffix:"_run_id")
                          ~f:(owner ~library_run_id))))))
  in
  (kept, temp)

(* The artifact cleanup's settings. They are startup settings ([state_config] refuses them), read
   here, during initialization; what they ask for happens later, at the first write into each tree
   ({!artifacts_tree_gate}, gh-ocannl-2570). *)
let clean_up_log_files_on_startup =
  get_global_flag ~default:true ~arg_name:"clean_up_log_files_on_startup"

let clean_up_build_files_on_startup =
  get_global_flag ~default:true ~arg_name:"clean_up_build_files_on_startup"

(* gh-ocannl-1462: [force_clean_up_artifacts_on_startup] empties a held directory anyway -- for a
   long-running process that would otherwise hold every later cleanup back -- and names a holder on
   stderr. It overrides the lock's gate only: the lock file stays (removing it would let later
   processes lock different files), and so do the owner-named artifacts of running owners, as in an
   unlocked cleanup. *)
let force_clean_up_artifacts_on_startup =
  get_global_flag ~default:false ~arg_name:"force_clean_up_artifacts_on_startup"

(* Use Unix.lstat to distinguish symlinks from real directories: Sys.is_directory follows symlinks,
   so a symlink inside build_files/log_files pointing outside the tree would cause recursion to
   delete unrelated files. We unlink the link itself instead of descending. *)
let lstat_kind path = try Some (Unix.lstat path).st_kind with Unix.Unix_error _ -> None

(* An artifact whose name records its owner (a kept library, gh-ocannl-1247) goes by that owner's
   liveness: another process that is still running may be between choosing the path and linking or
   loading it, or a profiler may still need it. One under this process's own OS id was left by a
   predecessor that had the id: the cleanup of a tree comes before this process's first write there,
   and the temporary-library sweep runs before this process's first temporary-library allocation. *)
let library_owner_running { owner_pid; _ } =
  owner_pid <> os_process_id () && process_alive owner_pid

(* [remove_scoped_artifacts_dir base] empties this process's directory of the artifact tree [base]
   (gh-ocannl-1335's lock permitting). Called once per process and tree, by {!artifacts_tree_gate},
   when the matching [clean_up_*_on_startup] is set. *)
let remove_scoped_artifacts_dir =
  let owner_running fname =
    Option.exists (parse_kept_library_name fname) ~f:library_owner_running
  in
  (* What the cleanup keeps: the lock files, and the kept libraries of a running owner. *)
  let keep fname = String.is_suffix fname ~suffix:Artifacts_lock.suffix || owner_running fname in
  (* Answers whether [dirname] is gone: a directory keeping something stays. The cleanup's own root
     is emptied but kept ([~keep_root]): a concurrent process of the same executable may already
     hold a path inside it that it has yet to write -- a kept library its compiler is about to link
     (gh-ocannl-1247), a debug source -- and removing the directory would fail that write. *)
  let rec remove_dir_if_exists ?(keep_root = false) dirname =
    match lstat_kind dirname with
    | None -> true
    | Some Unix.S_DIR -> (
        try
          let emptied =
            Array.fold (Stdlib.Sys.readdir dirname) ~init:true ~f:(fun emptied fname ->
                let path = Stdlib.Filename.concat dirname fname in
                match lstat_kind path with
                | Some Unix.S_DIR -> remove_dir_if_exists path && emptied
                | Some Unix.S_REG when keep fname -> false
                | Some _ | None -> (
                    (* Regular file, symlink (to file or dir), socket, etc.: unlink the entry, do
                       not follow. *)
                    try
                      Stdlib.Sys.remove path;
                      emptied
                    with Stdlib.Sys_error _ -> emptied))
          in
          if emptied && not keep_root then Stdlib.Sys.rmdir dirname;
          emptied && not keep_root
        with exn ->
          Stdio.eprintf "Failed to delete directory %s: %s\n%!" dirname (Exn.to_string exn);
          false)
    | Some _ -> (
        (* Symlink (even to a dir), regular file, etc.: unlink the entry. *)
        try
          Stdlib.Sys.remove dirname;
          true
        with exn ->
          Stdio.eprintf "Failed to delete %s (expected a directory): %s\n%!" dirname
            (Exn.to_string exn);
          false)
  in
  (* Empties [root] under the exclusive side of [base]'s artifact lock, taken without waiting. A
     lock that is held means a running sibling, and then nothing is removed (gh-ocannl-1335): the
     cleanup cannot tell the sibling's ownerless artifacts -- debug sources, logs -- from a finished
     run's, and not even an owner-named artifact whose owner looks gone is safe, since the lock
     reaches across PID namespaces (containers sharing the directory) where liveness does not. The
     stale ones go at the next cleanup that finds no sibling. A lock that cannot be taken at all --
     no lock file can be created, or the file system has no locks -- leaves the cleanup as it was
     before: owner-named artifacts of running owners stay, everything else goes. *)
  let force_clean_up = force_clean_up_artifacts_on_startup in
  let remove_root ~scope ~base root =
    (* Tried whenever [base] is a directory, [root] or not: a root absent now may be created, and
       written into under its lock, by a sibling before the removal below reads it. *)
    let lock =
      match lstat_kind base with
      | None ->
          (* Nothing to remove; whatever appears here from now on is a sibling's. *)
          `Absent
      | Some Unix.S_DIR -> (
          match Artifacts_lock.open_ ~scope base with
          | exception Unix.Unix_error ((Unix.EACCES | Unix.EPERM), _, _) ->
              (* A lock file another account created, which this one cannot open for writing:
                 whoever shares the directory may hold it, so take it as held. *)
              `Held (-1)
          | exception Unix.Unix_error _ -> `Unlockable
          | fd -> (
              match Unix.lockf fd Unix.F_TLOCK 0 with
              | () -> `Exclusive fd
              | exception Unix.Unix_error ((Unix.EAGAIN | Unix.EACCES | Unix.EWOULDBLOCK), _, _) ->
                  let holder = if force_clean_up then lock_holder_pid fd else -1 in
                  Unix.close fd;
                  `Held holder
              | exception Unix.Unix_error _ ->
                  Unix.close fd;
                  `Unlockable))
      | Some _ -> `Unlockable
    in
    Exn.protect
      ~f:(fun () ->
        match lock with
        | `Held holder when force_clean_up ->
            Stdio.eprintf
              "OCANNL: force_clean_up_artifacts_on_startup: emptying %s although a running process \
               holds its lock %s (%s); that process's artifacts there are removed.\n\
               %!"
              root
              (Artifacts_lock.path_in ~scope base)
              (if holder > 0 then
                 Printf.sprintf "held by pid %d, one of possibly several holders" holder
               else "holder pid unknown");
            ignore (remove_dir_if_exists ~keep_root:true root : bool)
        | `Held _ | `Absent -> ()
        | `Exclusive _ | `Unlockable -> ignore (remove_dir_if_exists ~keep_root:true root : bool))
      ~finally:(fun () ->
        match lock with
        | `Exclusive fd -> ( try Unix.close fd with Unix.Unix_error _ -> ())
        | `Held _ | `Absent | `Unlockable -> ())
  in
  (* Cleanup is scoped to this process's own subdirectory (see [artifacts_subdir]), so a starting
     test cannot delete the in-flight artifacts of a concurrently running one. If the artifact root
     itself is a symlink, skip the scoped cleanup rather than follow it: appending the subdirectory
     would resolve through the link, deleting files outside the working tree. *)
  fun ~scope base ->
    match scope with
    | None -> remove_root ~scope ~base base
    | Some p -> (
        match lstat_kind base with
        | Some Unix.S_DIR -> remove_root ~scope ~base (filename_concat base p)
        | Some _ | None -> ())

(* [artifacts_tree_gate ~clean base] answers the preparation that every write into the artifact tree
   [base] goes through: the first call in this process empties this process's directory of the tree
   when [clean] (the [clean_up_*_on_startup] setting), and no later call does -- not after a
   [chdir], nor after a stated [build_files_prefix], which a cleanup at startup never met either. A
   cleanup the lock held back (a sibling is running) or that failed counts as the attempt: a retry
   at a later write could remove what this process wrote in between. Deferred to here rather than
   run while [Utils] initializes, so that a process that writes no artifacts -- a read-only lookup
   such as [tools/routine_artifact.exe] -- removes nothing, with no list of such programs
   (gh-ocannl-2570). Domains wait on the mutex while the first call cleans, so nothing is written
   into the directory as it is emptied; the flag is not keyed by the process id, so a forked child
   never empties the directory its parent is writing in. *)
let artifacts_tree_gate ~clean base =
  let mutex = Stdlib.Mutex.create () in
  let attempted = Atomic.make false in
  fun ~scope ->
    if not (Atomic.get attempted) then
      Stdlib.Mutex.protect mutex (fun () ->
          if not (Atomic.get attempted) then
            Exn.protect
              ~f:(fun () -> if clean then remove_scoped_artifacts_dir ~scope base)
              ~finally:(fun () -> Atomic.set attempted true))

let prepare_build_files = artifacts_tree_gate ~clean:clean_up_build_files_on_startup "build_files"
let prepare_log_files = artifacts_tree_gate ~clean:clean_up_log_files_on_startup "log_files"

(** The directory generated-code debug files are written to (created if missing):
    [build_files/<prefix>/], where the prefix defaults to the executable's base name. The first
    call, of this and of every writer below, runs the tree's cleanup ({!artifacts_tree_gate}). *)
let build_files_dir () =
  let scope = artifacts_subdir () in
  prepare_build_files ~scope;
  ensure_artifacts_dir ~scope "build_files"

(** [build_file fname] is the path of the artifact [fname] in {!build_files_dir}, the same string as
    {!artifact_lookup}[ "build_files" fname]. Asking for it declares that this process writes there:
    from then on, the cleanup of a concurrently running process of the same executable leaves this
    process's artifacts alone. *)
let build_file fname =
  let scope = artifacts_subdir () in
  prepare_build_files ~scope;
  let dir = ensure_artifacts_dir ~scope "build_files" in
  Artifacts_lock.hold ~scope "build_files";
  filename_concat dir @@ clean_filename fname

let routine_artifact_path ?suffix ~extension name =
  build_file (routine_artifact_name ?suffix ~extension name)

(** [owned_artifact_file ~run_id ~extension base_name] is where this process keeps an artifact of
    [base_name]'s compile number [run_id]: beside [base_name]'s debug source, under the
    {!owned_artifact_name} no other compile, in this process or a concurrent one, uses. *)
let owned_artifact_file ~run_id ~extension base_name =
  build_file
    (owned_artifact_name ~pid:(os_process_id ()) ~nonce:(process_nonce ()) ~run_id ~extension
       base_name)

(** [kept_library_file ~run_id base_name] is where this process keeps the library of [base_name]'s
    compile number [run_id] under [output_dlls_in_build_directory] or
    [output_debug_files_in_build_directory]. *)
let kept_library_file ~run_id base_name =
  owned_artifact_file ~run_id ~extension:dynamic_library_extension base_name

(** The directory diagnostic and routine-debug logs are written to (created if missing):
    [log_files/<prefix>/], sharing the prefix resolution of {!build_files_dir}; its first call runs
    the tree's cleanup, as {!build_files_dir}'s does. *)
let log_files_dir () =
  let scope = artifacts_subdir () in
  prepare_log_files ~scope;
  ensure_artifacts_dir ~scope "log_files"

(* [diagn_log_file], in the given scope. *)
let log_file_in ~scope fname =
  prepare_log_files ~scope;
  let dir = ensure_artifacts_dir ~scope "log_files" in
  Artifacts_lock.hold ~scope "log_files";
  filename_concat dir @@ clean_filename fname

(** [diagn_log_file fname] is the path of the log [fname] in {!log_files_dir}, the same string as
    {!log_file_lookup}[ fname]; like {!build_file}, asking for it protects this process's logs from
    a concurrently running sibling's cleanup. *)
let diagn_log_file fname = log_file_in ~scope:(artifacts_subdir ()) fname

(* Temporary libraries of processes that are gone (gh-ocannl-1268). A cc compile removes its
   temporary library once it is loaded, but Windows refuses to delete a loaded DLL, so the library
   of a routine alive at exit stays behind (POSIX has already removed it, so this finds none there).
   Not gated by a setting: these are files their owner meant to remove, not artifacts anyone asked
   for. A running owner's library stays, as in the cleanup above; before this process's first
   temporary-library allocation, one under this process's own OS id was left by a predecessor that
   had the id. So does a library written less than [temp_library_sweep_min_age] ago: its owner may
   be running where this process cannot see it, between linking the library and loading it. The
   entry is read with [lstat] and must be a regular file, as a compile writes: in a shared temp
   directory, a symlink carrying such a name would otherwise be judged by its target's age, and a
   directory or other special file is not a library at all, so any non-regular entry stays. *)
let sweep_temp_libraries () =
  let temp_dir = Stdlib.Filename.get_temp_dir_name () in
  let aged_regular_file path =
    match Unix.lstat path with
    | { Unix.st_kind = Unix.S_REG; st_mtime; _ } ->
        Float.(Unix.gettimeofday () - st_mtime > temp_library_sweep_min_age)
    | _ | (exception Unix.Unix_error _) -> false
  in
  match Stdlib.Sys.readdir temp_dir with
  | exception Stdlib.Sys_error _ -> ()
  | entries ->
      Array.iter entries ~f:(fun fname ->
          let path = Stdlib.Filename.concat temp_dir fname in
          match parse_temp_library_name fname with
          | Some owner when (not (library_owner_running owner)) && aged_regular_file path -> (
              try Stdlib.Sys.remove path with Stdlib.Sys_error _ -> ())
          | Some _ | None -> ())

(* Runs {!sweep_temp_libraries} once per process, just before the first temporary-library allocation
   ({!temp_library_file}, gh-ocannl-2710), rather than while [Utils] initializes: a process that
   never allocates a temporary cc library -- a read-only tool, a GPU-only run, or a run keeping
   libraries in [build_files/] -- neither scans nor deletes in the temp directory. Domains wait on
   the mutex while the first call sweeps, so no temporary library of this process exists yet during
   the sweep; the flag is not keyed by the process id, so a forked child after the first allocation
   never re-sweeps under its parent's temporary libraries. *)
let sweep_temp_libraries_once =
  let mutex = Stdlib.Mutex.create () in
  let attempted = Atomic.make false in
  fun () ->
    if not (Atomic.get attempted) then
      Stdlib.Mutex.protect mutex (fun () ->
          if not (Atomic.get attempted) then
            Exn.protect ~f:sweep_temp_libraries ~finally:(fun () -> Atomic.set attempted true))

(** [temp_library_file ~run_id base_name] allocates a temporary library path in the system temp
    directory for [base_name]'s compile number [run_id], under an owner-recording
    {!temp_library_prefix} and {!dynamic_library_extension}. The first call in this process sweeps
    aged temporary libraries of departed owners once before allocating the path (gh-ocannl-1268,
    gh-ocannl-2710). *)
let temp_library_file ~run_id base_name =
  sweep_temp_libraries_once ();
  Stdlib.Filename.temp_file
    (temp_library_prefix ~pid:(os_process_id ()) ~nonce:(process_nonce ()) ~run_id base_name)
    dynamic_library_extension

(* The debug log's stem and the scope its path was resolved in, when the runtime writes a file; set
   once, while [get_local_debug_runtime] below initializes. *)
let debug_log_file : (string * string option) option ref = ref None
let debug_log_prepared = Atomic.make false

(* Prepares the debug log for writing -- its tree cleaned once, its directory created, its lock held
   -- in the scope its path was resolved in, the first time it is called. *)
let prepare_debug_log () =
  if not (Atomic.get debug_log_prepared) then (
    Option.iter !debug_log_file ~f:(fun (stem, scope) -> ignore (log_file_in ~scope stem : string));
    Atomic.set debug_log_prepared true)

let get_local_debug_runtime =
  let snapshot_every_sec =
    Option.join
    @@ str_nonempty ~f:Float.of_string_opt
    @@ get_global_arg ~default:"" ~arg_name:"snapshot_every_sec"
  in
  let time_tagged =
    match String.lowercase @@ get_global_arg ~default:"elapsed" ~arg_name:"time_tagged" with
    | "not_tagged" -> Minidebug_runtime.Not_tagged
    | "clock" -> Clock
    | "elapsed" -> Elapsed
    | s -> invalid_arg @@ "ocannl_time_tagged setting should be none, clock or elapsed; found: " ^ s
  in
  let elapsed_times =
    match String.lowercase @@ get_global_arg ~default:"not_reported" ~arg_name:"elapsed_times" with
    | "not_reported" -> Minidebug_runtime.Not_reported
    | "seconds" -> Seconds
    | "milliseconds" -> Milliseconds
    | "microseconds" -> Microseconds
    | "nanoseconds" -> Nanoseconds
    | s ->
        invalid_arg
        @@ "ocannl_elapsed_times setting should be not_reported, seconds or milliseconds, \
            microseconds or nanoseconds; found: " ^ s
  in
  let location_format =
    match String.lowercase @@ get_global_arg ~default:"beg_pos" ~arg_name:"location_format" with
    | "no_location" -> Minidebug_runtime.No_location
    | "file_only" -> File_only
    | "beg_line" -> Beg_line
    | "beg_pos" -> Beg_pos
    | "range_line" -> Range_line
    | "range_pos" -> Range_pos
    | s ->
        invalid_arg
        @@ "ocannl_location_format setting should be one of: no_location, file_only, beg_line, \
            beg_pos, range_line, range_pos; found: " ^ s
  in
  let backend, toc_flame_graph, printbox_backend =
    match
      String.lowercase @@ String.strip @@ get_global_arg ~default:"db" ~arg_name:"debug_backend"
    with
    | "text" -> (`Printbox, false, `Text)
    | "html" -> (`Printbox, true, `Html Minidebug_runtime.default_html_config)
    | "markdown" -> (`Printbox, false, `Markdown Minidebug_runtime.default_md_config)
    | "flushing" -> (`Flushing, true, `Text)
    | "db" -> (`Db, false, `Text)
    | s ->
        invalid_arg
        @@ "ocannl_debug_backend setting should be text, html, markdown, flushing or db; found: "
        ^ s
  in
  let hyperlink = get_global_arg ~default:"./" ~arg_name:"hyperlink_prefix" in
  let print_scope_ids = get_global_flag ~default:false ~arg_name:"logs_print_scope_ids" in
  let verbose_scope_ids = get_global_flag ~default:false ~arg_name:"logs_verbose_scope_ids" in
  let log_main_domain_to_stdout =
    get_global_flag ~default:false ~arg_name:"log_main_domain_to_stdout"
  in
  let file_stem =
    if log_main_domain_to_stdout then None
    else Some (get_global_arg ~default:"debug" ~arg_name:"log_file_stem")
  in
  (* Paths only: the log tree is prepared for writing when the runtime is first asked for (the end
     of this definition), not while [Utils] initializes (gh-ocannl-2570). *)
  let filename = Option.map file_stem ~f:log_file_lookup in
  let prev_run_file =
    let prefix = str_nonempty ~f:Fn.id @@ get_global_arg ~default:"" ~arg_name:"prev_run_prefix" in
    Option.map2 prefix file_stem ~f:(fun prefix stem -> log_file_lookup @@ prefix ^ stem ^ ".raw")
  in
  let toc_entry_minimal_depth =
    Option.to_list
    @@ Option.map ~f:(fun n -> Minidebug_runtime.Minimal_depth n)
    @@ registered_int_or_unset ~arg_name:"toc_entry_minimal_depth"
  in
  let toc_entry_minimal_size =
    Option.to_list
    @@ Option.map ~f:(fun n -> Minidebug_runtime.Minimal_size n)
    @@ registered_int_or_unset ~arg_name:"toc_entry_minimal_size"
  in
  let toc_entry_minimal_span =
    let parse arg =
      if String.is_empty arg then Some []
      else
        let len = String.length arg in
        if len < 3 then None
        else
          let count_s, unit_s = (String.prefix arg (len - 2), String.suffix arg 2) in
          let period =
            match unit_s with
            | "ns" -> Some Mtime.Span.ns
            | "us" -> Some Mtime.Span.us
            | "ms" -> Some Mtime.Span.ms
            | _ -> None
          in
          match (Int.of_string_opt count_s, period) with
          | Some n, Some p when n >= 0 -> Some [ Minidebug_runtime.Minimal_span Mtime.Span.(n * p) ]
          | _ -> None
    in
    registered_keyword ~arg_name:"toc_entry_minimal_span"
      ~expected:"a non-negative integer followed by ns, us or ms, or nothing to leave it unset"
      ~parse
  in
  let toc_entry =
    Minidebug_runtime.And (toc_entry_minimal_depth @ toc_entry_minimal_size @ toc_entry_minimal_span)
  in
  let debug_highlights =
    let arg = get_global_arg ~default:"" ~arg_name:"debug_highlights" in
    if String.is_empty arg then [] else String.split arg ~on:'|'
  in
  let highlight_re =
    let arg = get_global_arg ~default:"" ~arg_name:"debug_highlight_pcre" in
    Option.to_list @@ str_nonempty ~f:Re.Pcre.re arg
  in
  let highlight_terms = Re.(alt (highlight_re @ List.map debug_highlights ~f:str)) in
  let diff_ignore_pattern =
    str_nonempty ~f:Re.Pcre.re @@ get_global_arg ~default:"" ~arg_name:"diff_ignore_pattern_pcre"
  in
  let max_distance_factor = registered_int_or_unset ~arg_name:"diff_max_distance_factor" in
  let scope_id_pairs =
    let pairs_str = get_global_arg ~default:"" ~arg_name:"debug_scope_id_pairs" in
    if String.is_empty pairs_str then []
    else
      String.split pairs_str ~on:';'
      |> List.filter_map ~f:(fun pair_str ->
          match String.split pair_str ~on:',' with
          | [ id1; id2 ] ->
              Option.try_with (fun () ->
                  (Int.of_string (String.strip id1), Int.of_string (String.strip id2)))
          | _ -> None)
  in
  let truncate_children = registered_int_or_unset ~arg_name:"debug_log_truncate_children" in
  let prune_upto = registered_int_or_unset ~arg_name:"debug_log_prune_upto" in
  let name = get_global_arg ~default:"debug" ~arg_name:"log_file_stem" in
  (* The log a file-backed runtime writes: the database backend writes one even when the main domain
     logs to stdout. *)
  let log_stem = match (backend, file_stem) with `Db, None -> Some name | _, stem -> stem in
  debug_log_file := Option.map log_stem ~f:(fun stem -> (stem, artifacts_subdir ()));
  let runtime =
    match (backend, filename) with
    | `Flushing, None ->
        Minidebug_runtime.prefixed_runtime_flushing ~time_tagged ~elapsed_times ~location_format
          ~print_scope_ids ~verbose_scope_ids ~global_prefix:name ~for_append:false
          ~log_level:original_log_level ()
    | `Flushing, Some filename ->
        Minidebug_runtime.local_runtime_flushing ~time_tagged ~elapsed_times ~location_format
          ~print_scope_ids ~verbose_scope_ids ~global_prefix:name ~for_append:false
          ~log_level:original_log_level filename
    | `Printbox, None ->
        Minidebug_runtime.prefixed_runtime ~time_tagged ~elapsed_times ~location_format
          ~print_scope_ids ~verbose_scope_ids ~global_prefix:name ~toc_entry
          ~toc_specific_hyperlink:"" ~highlight_terms ?truncate_children
          ~exclude_on_path:Re.(str "env")
          ~log_level:original_log_level ?snapshot_every_sec ()
    | `Printbox, Some filename ->
        Minidebug_runtime.local_runtime ~time_tagged ~elapsed_times ~location_format
          ~print_scope_ids ~verbose_scope_ids ~global_prefix:name ~toc_flame_graph
          ~flame_graph_separation:50 ~toc_entry ~for_append:false ~max_inline_sexp_length:120
          ~hyperlink ~toc_specific_hyperlink:"" ~highlight_terms ?truncate_children
          ~exclude_on_path:Re.(str "env")
          ?prune_upto ~backend:printbox_backend ~log_level:original_log_level ?snapshot_every_sec
          ?prev_run_file ?diff_ignore_pattern ?max_distance_factor ~scope_id_pairs filename
    | `Db, _ ->
        let filename = Option.value ~default:(log_file_lookup name) filename in
        let db =
          Minidebug_db.debug_db_file ~time_tagged ~elapsed_times ~print_scope_ids ~verbose_scope_ids
            ~run_name:name ~log_level:original_log_level filename
        in
        fun () -> db
  in
  match log_stem with
  | None -> runtime
  | Some _ ->
      (* The log is prepared before ppx_minidebug can open a file, and no earlier. The printbox
         runtime opens its [.raw] companion when a thread first asks for it, so it is prepared at
         that request. The database and flushing runtimes open their files only at a log level above
         0 (the flushing one when a thread first asks for it, the database one at its first entry),
         so they are prepared at the first request that finds the level above 0 -- the configured
         level, at the first request, or one [set_log_level] raised since: a build with tracing
         compiled in asks for the runtime while [Utils] initializes ([restore_settings]), and at
         level 0 that prepares nothing, so a read-only lookup still removes nothing. [set_log_level]
         prepares the log before raising the level from 0. *)
      let opens_on_request = match backend with `Printbox -> true | `Flushing | `Db -> false in
      fun () ->
        (* Before the first request the runtime's level is the configured one. *)
        if opens_on_request || original_log_level > 0 then prepare_debug_log ();
        let rt = runtime () in
        (if not (Atomic.get debug_log_prepared) then
           let module D = (val rt) in
           if !D.log_level > 0 then prepare_debug_log ());
        rt

let _get_local_debug_runtime = get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_UTILS=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_UTILS"]

(* [%%global_debug_interrupts { max_nesting_depth = 100; max_num_children = 1000 }] *)

(* Whether a [set_log_level] call left the debug runtime at a level other than the configured one,
   which the runtime is created at. *)
let runtime_log_level_moved = Atomic.make false

let%diagn_sexp set_log_level level =
  settings.log_level <- level;
  Atomic.set runtime_log_level_moved (level <> original_log_level);
  [%log
    "Set log_level to",
    (* A level above 0 lets the runtime write: its log is prepared first (gh-ocannl-2570). *)
    (if level > 0 then prepare_debug_log ();
     Debug_runtime.log_level := level;
     level
      : int)]

(* A disabled routine-log request is diagnosed once per process, including repeated restores. *)
let routine_log_level_noticed = Atomic.make false

let routine_log_level_notice =
  "OCANNL notice: debug_log_from_routines=true is currently inactive: routine logging requires \
   log_level > 1. Set log_level=2 in the configuration, or raise it at runtime with \
   Utils.set_log_level / Train.CDSL.enable_all_debugs. This notice is printed once."

let restore_settings () =
  (* The traced [set_log_level] asks for the debug runtime, which can prepare its log for writing
     (gh-ocannl-2570); the runtime is created at the configured level, so it is called only when the
     level was moved since. *)
  if settings.log_level <> original_log_level || Atomic.get runtime_log_level_moved then
    set_log_level original_log_level;
  settings.debug_log_from_routines <-
    get_global_flag ~default:false ~arg_name:"debug_log_from_routines";
  if
    settings.debug_log_from_routines && settings.log_level <= 1
    && Atomic.compare_and_set routine_log_level_noticed false true
  then Stdio.eprintf "%s\n%!" routine_log_level_notice;
  settings.output_debug_files_in_build_directory <-
    get_global_flag ~default:false ~arg_name:"output_debug_files_in_build_directory";
  settings.fixed_state_for_init <-
    (let seed = get_global_arg ~arg_name:"fixed_state_for_init" ~default:"" in
     if String.is_empty seed then None
     else
       match Int.of_string_opt (String.strip seed) with
       | Some n -> Some n
       | None ->
           raise
             (Invalid_config_value
                { key = "fixed_state_for_init"; value = seed; expected = "an integer" }));
  settings.print_decimals_precision <- registered_int ~arg_name:"print_decimals_precision";
  settings.check_half_prec_constants_cutoff <-
    Some (registered_float ~arg_name:"check_half_prec_constants_cutoff");
  settings.default_prng_variant <- get_global_arg ~default:"light" ~arg_name:"default_prng_variant";
  (* [big_models] is the pre-gh-ocannl-344 name; read it as a fallback so existing configs / CLI /
     OCANNL_BIG_MODELS still enable 64-bit index and pool-offset widths when [large_models] is
     unset. The fallback is taken on the source, not by passing [big_models]' value as
     [large_models]' default: that would read [large_models] under a second default whenever
     [big_models] changed between two [restore_settings] (gh-ocannl-1861). *)
  settings.large_models <-
    (let big_models = get_global_flag ~default:false ~arg_name:"big_models" in
     match get_global_arg_with_source ~default:"false" ~arg_name:"large_models" with
     | _, From_default -> big_models
     | value, _ -> bool_of_config_string ~arg_name:"large_models" value)

(* At initialization the runtime is at the configured level already: restoring it asks for no
   runtime, so a process that never logs -- a read-only lookup -- prepares no log, in a build with
   tracing compiled in too. *)
let () =
  settings.log_level <- original_log_level;
  restore_settings ()

(* An argument that ADDRESSES OCANNL -- it carries the prefix -- and that no known key would be read
   from. Only the qualified spellings are eligible: a prefix-free `--verbose` belongs to the host
   application, and OCANNL has no standing to call it unknown.

   The test is "would some key read this argument", asked of {!cmdline_arg_is_config_key}. Its union
   of candidate prefixes is unchanged by the longest-key ownership in {!cmdline_arg_value}, so the
   warning and reader agree about which arguments are read. *)
let () =
  (* The leading dash is what makes an argument addressed rather than positional, which is why
     `cmdline_var_names` no longer reads bare qualified spellings: these four prefixes now cover
     every spelling it emits, so nothing is read that cannot also be diagnosed (Codex P2 on PR
     #363). A bare `ocannl_config` on a host tool's commandline is a path, and stays one.

     Case-folded, because the uppercase spellings are read too: `--OCANNL_LOG_LEVEL=1` is a setting,
     `--OCANNL_NOT_A_KEY=1` is a mistake, and both address OCANNL. *)
  let ocannl_prefixes = [ "--ocannl_"; "--ocannl-"; "-ocannl_"; "-ocannl-" ] in
  let addresses_ocannl arg =
    let lower = String.lowercase arg in
    List.exists ocannl_prefixes ~f:(fun p -> String.is_prefix ~prefix:p lower)
  in
  (* On an [ocannl]-prefixed argument the per-key [qualified_only] of {!cmdline_arg_is_config_key}
     coincides with matching every key's qualified spellings — unqualified spellings cannot match a
     prefixed argument — so the warning and the tools' pass-through share one predicate and cannot
     drift apart. *)
  Array.iter Stdlib.Sys.argv ~f:(fun arg ->
      if addresses_ocannl arg && not (cmdline_arg_is_config_key arg) then
        Stdio.eprintf "OCANNL warning: unknown commandline argument %S\n%!" arg)

let with_runtime_debug () = settings.output_debug_files_in_build_directory && settings.log_level > 1
let debug_log_from_routines () = settings.debug_log_from_routines && settings.log_level > 1
let never_capture_stdout () = get_global_flag ~default:false ~arg_name:"never_capture_stdout"

(* gh-ocannl-1308: the test-only forced [Tile_mma] decline; documented in the interface. *)
let force_tile_mma_decline_from_env =
  match Stdlib.Sys.getenv_opt "OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE" with
  | None | Some ("" | "0") -> Ok false
  | Some "1" -> Ok true
  | Some other -> Error other

let force_tile_mma_decline : bool option ref = ref None

let tile_mma_decline_forced () =
  match !force_tile_mma_decline with
  | Some forced -> forced
  | None -> (
      match force_tile_mma_decline_from_env with
      | Ok forced -> forced
      | Error value ->
          invalid_arg
            (Printf.sprintf
               "OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE=%S: expected 1 (force every Tile_mma to \
                decline), 0 or empty (off)"
               value))

external detach_c_stderr : unit -> bool = "ocannl_detach_c_stderr"
(** Move the C runtime's [stderr] onto its own descriptor, duplicated from the process's real
    stderr, so that foreign C libraries' diagnostics follow the real stderr rather than whatever
    later takes over fd 2 (gh-ocannl-1031). Reports whether it took effect.

    The chatter that forced it is ROCm's: Ubuntu 26.04 ships an assertions-enabled libhsa-runtime64
    7.1.0, whose live [debug_print] costs one [Signal 0x... time stamps may be invalid.] per
    [hipEventRecord] -- unavoidably, since ROCclr profiles every event marker regardless of
    [hipEventDisableTiming] and no runtime switch reaches the print. That belongs on stderr and the
    project already treats stderr as the chatter channel, but ppx_expect redirects fd 1 AND fd 2
    into the file it diffs, so the chatter lands in a [%%expect] golden. Nothing is filtered here:
    the lines still reach the real stderr and the run log, and OCaml's own [Stdlib.stderr] keeps
    writing to fd 2, so the library's own diagnostics are unchanged. *)

(* At module initialization, so the descriptor is duplicated from the real stderr before any test
   harness or capture wrapper has had a chance to redirect fd 2. *)
let c_stderr_detached =
  get_global_flag ~default:true ~arg_name:"detach_c_stderr" && detach_c_stderr ()

external host_is_darwin_stub : unit -> bool = "ocannl_host_is_darwin"
external host_is_arm64_stub : unit -> bool = "ocannl_host_is_arm64"

(* gh-ocannl-1741: the build target's answer, so no caller shells out to [uname]. See the
   interface. *)
let host_is_darwin = host_is_darwin_stub ()
let host_is_darwin_arm64 = host_is_darwin && host_is_arm64_stub ()

external c_stderr_replaceable : unit -> bool = "ocannl_c_stderr_replaceable"
(** Whether this C runtime's [stderr] can be replaced at all (glibc, Darwin): the predicate both
    {!detach_c_stderr} and {!collapse_c_stderr_noise} are compiled under, so a test can tell a host
    that cannot from a stub that failed. *)

external collapse_c_stderr_noise : unit -> bool = "ocannl_collapse_c_stderr_noise"
(** Replace the C runtime's [stderr] by a stream that writes through to the same descriptor but
    collapses the ROCm runtime's [Signal 0x... time stamps may be invalid.] lines into a count
    (gh-ocannl-1370): the first is written, with a note that later ones are counted, and the count
    is reported in one line at exit. Every other byte is written through at once and in order.
    Reports whether it took effect (glibc and Darwin only). Idempotent.

    {!c_stderr_detached} keeps the line out of a ppx_expect golden, but not off the run log, where
    an assertions-enabled ROCr prints one per recorded event -- 268,172 for one autotuning test --
    and Dune truncates a long action output from the middle, which is where the test's own
    diagnostics were. *)

(** Whether the C runtime's [stderr] collapses the ROCm runtime's per-event chatter, installing the
    filter on first force when [collapse_foreign_stderr_noise] (default true) asks for it. The HIP
    backend forces it when it opens a device, before creating its stream; nothing else does, so no
    other process's C stream is replaced. *)
let c_stderr_noise_collapsed =
  lazy
    (get_global_flag ~default:true ~arg_name:"collapse_foreign_stderr_noise"
    && collapse_c_stderr_noise ())

(** What {!bounded_exit_teardown} did with one resource. *)
type exit_teardown_outcome =
  | Torn_down
  | Disabled  (** [exit_stream_teardown_timeout] is [0] or negative. *)
  | Still_busy  (** Not idle within the bound: left to the driver, never waited on further. *)
  | Failed of exn  (** [is_idle] or [teardown] raised; the exception is swallowed. *)

(** The [exit_stream_teardown_timeout] in effect when the setting is absent or not a finite number.
*)
let default_exit_stream_teardown_timeout = 2.0

type exit_teardown_resource = { what : string; is_idle : unit -> bool; teardown : unit -> unit }
(** One resource for {!bounded_exit_teardown}: [what] names it in diagnostics. *)

let exit_teardown_observer : (what:string -> exit_teardown_outcome -> unit) option ref = ref None

(* A setting giving a number of seconds, stripped, when it is finite: [inf] would make a bound wait
   forever. Its readers fall back to their default, saying so, on [None]. *)
let finite_seconds_of_string setting =
  Option.filter (Float.of_string_opt (String.strip setting)) ~f:Float.is_finite

(** Process-exit teardown of device resources (a GPU backend's streams), under ONE bound shared by
    all of them (gh-ocannl-1036). Meant to run from [Stdlib.at_exit]: polls every resource's
    [is_idle] in turn, calls a resource's [teardown] as soon as it is idle, and stops at
    [exit_stream_teardown_timeout] seconds after the call, leaving whatever is still busy to the
    driver -- so a process whose devices are hung is delayed at exit by at most the bound, however
    many there are, and is never held. [teardown] itself must therefore not wait for the device
    beyond what [is_idle] already established. Returns one outcome per resource, in order.

    Nothing escapes, diagnostics included (stderr may be closed or broken by exit time): an
    exception at exit would replace the program's own exit status or uncaught-exception report. A
    process that dies by a fatal signal never runs [at_exit] at all; one that ends on an uncaught
    exception does (the runtime runs [at_exit] before reporting it), which is why the bound, not an
    exit-status test, is what keeps a failing process from being held. *)
let bounded_exit_teardown_unobserved (resources : exit_teardown_resource list) :
    exit_teardown_outcome list =
  let note fmt =
    Printf.ksprintf (fun line -> try Stdio.eprintf "OCANNL: %s\n%!" line with _ -> ()) fmt
  in
  let default = default_exit_stream_teardown_timeout in
  let setting =
    try
      Some
        (get_global_arg ~default:(Float.to_string default) ~arg_name:"exit_stream_teardown_timeout")
    with _ -> None
  in
  (* A value that is not a finite number would break the bound ([inf] polls forever) or raise
     outside the handlers below; it falls back to the default instead. *)
  let timeout =
    match Option.bind setting ~f:finite_seconds_of_string with
    | Some t -> t
    | None ->
        note "exit_stream_teardown_timeout=%s is not a finite number of seconds; using %g"
          (Option.value setting ~default:"<unreadable>")
          default;
        default
  in
  if Float.(timeout <= 0.) then List.map resources ~f:(fun _ -> Disabled)
  else
    let started = Mtime_clock.counter () in
    let elapsed () = Mtime.Span.to_float_ns (Mtime_clock.count started) /. 1e9 in
    let resources = Array.of_list resources in
    let outcomes = Array.map resources ~f:(fun _ -> None) in
    let attempt i { what; is_idle; teardown } =
      match is_idle () with
      | false -> ()
      | true -> (
          match teardown () with
          | () -> outcomes.(i) <- Some Torn_down
          | exception e ->
              note "tearing down %s at process exit failed: %s" what (Exn.to_string e);
              outcomes.(i) <- Some (Failed e))
      | exception e ->
          note "polling %s at process exit failed: %s" what (Exn.to_string e);
          outcomes.(i) <- Some (Failed e)
    in
    let rec poll () =
      Array.iteri resources ~f:(fun i r -> if Option.is_none outcomes.(i) then attempt i r);
      if Array.exists outcomes ~f:Option.is_none then
        if Float.(elapsed () < timeout) then (
          (* A signal can interrupt the sleep (EINTR); the deadline, not the sleep, ends the
             wait. *)
          (try Unix.sleepf 0.001 with _ -> ());
          poll ())
        else
          Array.iteri resources ~f:(fun i { what; _ } ->
              if Option.is_none outcomes.(i) then (
                note
                  "%s still busy after %.3fs of process exit; left for the driver to reclaim \
                   (exit_stream_teardown_timeout=%g)"
                  what (elapsed ()) timeout;
                outcomes.(i) <- Some Still_busy))
    in
    poll ();
    Array.to_list outcomes |> List.map ~f:(Option.value ~default:Still_busy)

(* The observer runs after every outcome is settled, and like the rest of the teardown nothing it
   raises escapes. *)
let bounded_exit_teardown resources =
  let outcomes = bounded_exit_teardown_unobserved resources in
  Option.iter !exit_teardown_observer ~f:(fun observe ->
      List.iter2_exn resources outcomes ~f:(fun { what; _ } outcome ->
          try observe ~what outcome with _ -> ()));
  outcomes

external device_init_deadline_supported : unit -> bool = "ocannl_device_init_deadline_supported"
(** Whether this build can arm the device-init deadline at all (not on Windows, which has no
    SIGALRM): the predicate {!with_device_init_deadline}'s stubs are compiled under. *)

(** The fixed start of the diagnostic the deadline writes. [tools/test-run.sh]'s digest recognizes a
    wedged device by it, and [test/operations/device_init_deadline] checks that the two agree. *)
let device_init_deadline_tag = "OCANNL device_init_deadline:"

(** Test-only: when set, {!with_device_init_deadline} runs it inside the guarded region, before the
    guarded initialization -- so a test can simulate a stuck initialization (a sleep) and, by
    raising, skip the real one. *)
let device_init_test_stall : (unit -> unit) option ref = ref None

(** Test-only: when set, a GPU backend's one-time driver initialization (HIP's [hipInit]) runs it
    right before the driver call, inside that initialization's own guarded region -- so a test can
    simulate a driver whose initialization is stuck, wherever the initialization is forced from
    (gh-ocannl-1446). *)
let driver_init_test_stall : (unit -> unit) option ref = ref None

let default_device_init_deadline = 120.0

(** The pieces of {!with_device_init_deadline}: its C stubs ([utils_stubs.c]) and its setting. *)
module Device_init_deadline_internals = struct
  external arm : float -> string -> int = "ocannl_device_init_deadline_arm"
  (** A positive generation when armed, 0 when not armed, -1 when it could not be armed. *)

  external disarm : int -> unit = "ocannl_device_init_deadline_disarm"
  (** Takes back the deadline of the arm that returned this generation, and no other. *)

  let default = default_device_init_deadline

  (* Read once, at module initialization, while the process has one domain: the configuration reader
     records every access in a table no two domains may touch at once, and a guarded call can come
     from any domain, beside any other domain's configuration reads. *)
  let seconds =
    let setting =
      get_global_arg ~default:(Float.to_string default) ~arg_name:"device_init_deadline"
    in
    match finite_seconds_of_string setting with
    | Some t -> t
    | None ->
        Stdio.eprintf
          "OCANNL: device_init_deadline=%s is not a finite number of seconds; using %g\n%!" setting
          default;
        default
end

(* gh-ocannl-2134: the shared body of a bounded device wait. Spins for the first
   [poll_spin_seconds], so a timing window's sub-millisecond waits keep their resolution (the
   CUDA/HIP drivers' own default synchronization spins too), then sleeps a millisecond between
   polls, at most 1% of any wait that long. [ready] is asked once more at the bound, so work that
   completed while the host was descheduled is never read as an expiry. *)

let poll_spin_seconds = 0.1

let poll_within ~seconds ready =
  ready ()
  ||
  let started = Mtime_clock.counter () in
  let elapsed () = Mtime.Span.to_float_ns (Mtime_clock.count started) /. 1e9 in
  let rec loop () =
    ready ()
    ||
    let e = elapsed () in
    if Float.(e >= seconds) then ready ()
    else (
      if Float.(e >= poll_spin_seconds) then Unix.sleepf 0.001 else Stdlib.Domain.cpu_relax ();
      loop ())
  in
  loop ()

(** [with_device_init_deadline ~backend_name f] runs [f] -- a GPU backend's device discovery, device
    query or device opening -- under a deadline of [device_init_deadline] seconds (gh-ocannl-1281;
    [0] or negative disables; 120 when the setting is absent or not a finite number): if [f] has not
    returned by then, the process writes a diagnostic opening with {!device_init_deadline_tag},
    naming the backend and the key, and dies by SIGALRM (status 142), since a wedged driver never
    returns and nothing in-process can unwind out of it. The bound is a watchdog thread of the C
    stubs ([utils_stubs.c]), not a signal handler or the real-time timer, so the program's own
    timers, handlers and signal masks are left alone. The deadline is disarmed when [f] returns or
    raises, so it is never armed across user code, and it is not armed at all when SIGALRM does not
    have its default disposition (killing by it would have to override the program's own) or on
    Windows.

    Guarded regions are serialized process-wide, in the stubs: the watchdog holds one deadline at a
    time, and a region entered while another thread's is armed waits for it, bounded by its
    deadline. A region entered from inside the same thread's armed one runs under the outer
    deadline. A region's exit takes back its own deadline and no other: one a [fork] child inherited
    on its stack leaves alone a deadline the child armed meanwhile (gh-ocannl-1446).

    Boundary: the disposition of SIGALRM is read when a region arms. A handler a thread installs
    while the region runs is overridden only if the region outlives its bound, to die by the default
    action.

    A healthy device initializes in well under a second (the harness's device probe, a whole fresh
    process, answers in 0.2-0.6 s), so the default is generous for cold starts on loaded, WSL2 or
    freshly installed boxes. *)
let with_device_init_deadline ~backend_name f =
  let module Stub = Device_init_deadline_internals in
  let seconds = Stub.seconds in
  let generation =
    if Float.(seconds <= 0.) then 0
    else
      match
        Stub.arm seconds
          (Printf.sprintf
             "\n\
              %s %s device initialization or query did not finish within %gs; the device or driver \
              is likely wedged. Dying by SIGALRM. The bound is the config key device_init_deadline \
              (seconds; 0 disables; gh-ocannl-1281).\n"
             device_init_deadline_tag backend_name seconds)
      with
      | generation when generation >= 0 -> generation
      | _ ->
          (* Fail closed: a configured bound that cannot be armed is not "no bound". *)
          failwith
            (Printf.sprintf
               "OCANNL: cannot arm the %gs device_init_deadline before a %s driver call: its \
                watchdog thread could not be started (device_init_deadline=0 proceeds without the \
                bound; gh-ocannl-1281)"
               seconds backend_name)
  in
  Exn.protect
    ~f:(fun () ->
      Option.iter !device_init_test_stall ~f:(fun stall -> stall ());
      f ())
    ~finally:(fun () -> if generation > 0 then Stub.disarm generation)

(** A fresh non-negative integer per call, wrapping to 0 on overflow. Backends use it to tell one
    run of a kernel from the next: cc names each dynamically loaded library by it (there can be only
    one library of a given name in a process), and the GPU backends prefix a launch's routine logs
    with it. Process-wide rather than per backend, so that ids never collide across the backends a
    process links. *)
let get_global_run_id =
  (* Atomic: cc library paths rely on these ids being unique within the process (gh-ocannl-1197). *)
  let next_id = Atomic.make 0 in
  fun () -> Atomic.fetch_and_add next_id 1 + 1

let rec union_find ~equal map ~key ~rank =
  match Map.find map key with
  | None -> (key, rank)
  | Some data ->
      if equal key data then (key, rank) else union_find ~equal map ~key:data ~rank:(rank + 1)

let union_add ~equal map k1 k2 =
  if equal k1 k2 then map
  else
    let root1, rank1 = union_find ~equal map ~key:k1 ~rank:0
    and root2, rank2 = union_find ~equal map ~key:k2 ~rank:0 in
    if rank1 < rank2 then Map.update map root1 ~f:(fun _ -> root2)
    else Map.update map root2 ~f:(fun _ -> root1)

(** Filters the list keeping the first occurrence of each element. *)
let unique_keep_first ~equal l =
  let rec loop acc = function
    | [] -> List.rev acc
    | hd :: tl -> if List.mem acc hd ~equal then loop acc tl else loop (hd :: acc) tl
  in
  loop [] l

(** Returns the multiset difference of [l1] and [l2], where [l1] and [l2] must be sorted in
    increasing order. *)
let sorted_diff ~compare l1 l2 =
  let rec loop acc l1 l2 =
    match (l1, l2) with
    | [], _ -> List.rev acc
    | l1, [] -> List.rev_append acc l1
    | h1 :: t1, h2 :: t2 -> (
        match compare h1 h2 with
        | c when c < 0 -> loop (h1 :: acc) t1 l2
        | 0 ->
            (* Depending on this line this can be either a set diff or a multiset: currently it's
               multiset diff. *)
            loop acc t1 t2
        | _ -> loop acc l1 t2)
  in
  (loop [] l1 l2 [@nontail])

(** Removes the first occurrence of an element from the list that is equal to the given element. *)
let remove_elem ~equal elem l =
  let rec loop acc = function
    | [] -> List.rev acc
    | hd :: tl -> if equal elem hd then List.rev_append acc tl else loop (hd :: acc) tl
  in
  loop [] l

type atomic_bool = bool Atomic.t

let sexp_of_atomic_bool flag = sexp_of_bool @@ Atomic.get flag

type atomic_int = int Atomic.t

let sexp_of_atomic_int flag = sexp_of_int @@ Atomic.get flag

let sexp_append ~elem = function
  | Sexp.List l -> Sexp.List (elem :: l)
  | Sexp.Atom _ as e2 -> Sexp.List [ elem; e2 ]

let sexp_mem ~elem = function
  | Sexp.Atom _ as e2 -> Sexp.equal elem e2
  | Sexp.List l -> Sexp.(List.mem ~equal l elem)

(** {2 Rendering a double as text (gh-ocannl-623, gh-ocannl-713)} *)

(** [s] with any exponent's leading zeros removed, so that the rendering does not depend on which C
    runtime formatted it.

    OCaml's [%g] goes through the platform's [snprintf], and the Windows runtimes pad the exponent
    to three digits ([1e+020] where glibc writes [1e+20]) -- which would make generated kernels, IR
    dumps, and any golden quoting one, differ by platform. Both spellings denote the same number, so
    this is about the artifact being reproducible rather than about the value. Digits that are not
    padding are kept: [1e-300] stays itself. *)
let normalize_exponent s =
  match String.findi s ~f:(fun _ ch -> Char.(ch = 'e' || ch = 'E')) with
  | None -> s
  | Some (i, _) ->
      let mantissa = String.prefix s i and exp = String.drop_prefix s (i + 1) in
      let sign, digits =
        match String.chop_prefix exp ~prefix:"+" with
        | Some d -> ("+", d)
        | None -> (
            match String.chop_prefix exp ~prefix:"-" with Some d -> ("-", d) | None -> ("", exp))
      in
      if String.is_empty digits || not (String.for_all digits ~f:Char.is_digit) then s
      else
        let stripped = String.lstrip digits ~drop:(Char.equal '0') in
        let stripped = if String.is_empty stripped then "0" else stripped in
        mantissa ^ "e" ^ sign ^ stripped

(** The decimal spelling of the double [c]: a floating literal -- a radix point or an exponent is
    always present -- that parses back to exactly [c].

    Two properties [%.16g] alone gets wrong, and both of them matter wherever a constant is written
    down: in emitted kernel text ([C_syntax.c_float_literal], gh-ocannl-623) and in the IR dumps
    ({!Low_level.to_doc} and {!Low_level.to_doc_cstyle}, gh-ocannl-713).

    - {b It is a floating literal, not an integer one.} [%.16g] of a value with no fractional part
      has no radix point, so [2.] comes out as ["2"] and [-0.] as ["-0"] -- the integer zero, hence
      [+0.0] once read as C, and indistinguishable from [+0.] to a reader of a dump. That is the one
      distinction the gh-ocannl-615 chase was about: asking whether a [-0.0] in host data survives
      to the kernel, and being answered [:= 0] either way. Forcing the radix point closes the whole
      class at once.
    - {b It round-trips.} 16 significant digits do not recover every double: [0.1 +. 0.2] prints as
      ["0.3"], which is a {e different} double, and so a constant whose 17th digit matters displays
      identically to one whose does not. The rendering therefore retries at [%.17g] -- the width
      IEEE-754 guarantees -- whenever the 16-digit spelling does not parse back to [c]. Values that
      already round-trip keep their exact previous spelling, which is why goldens move only by the
      appended [.0].

    Non-finite values get [%.16g]'s words ([inf], [-inf], [nan]): they have no decimal spelling at
    all, and appending a radix point to one would produce a token that is neither. A caller whose
    dialect needs its own spelling handles them before calling -- [C_syntax.c_float_literal] spells
    C's [INFINITY] and [NAN], while an IR dump, which is not C, keeps the words. *)
let decimal_float_literal c =
  if not (Float.is_finite c) then Printf.sprintf "%.16g" c
  else
    let s =
      let s16 = Printf.sprintf "%.16g" c in
      if Float.equal (Float.of_string s16) c then s16 else Printf.sprintf "%.17g" c
    in
    (* [%g] emits a radix point or an exponent for everything else, and either one makes the token a
       floating literal. *)
    if String.exists s ~f:(function '.' | 'e' | 'E' -> true | _ -> false) then normalize_exponent s
    else s ^ ".0"

module Lazy = struct
  include Lazy

  let sexp_of_t = Minidebug_runtime.sexp_of_lazy_t
  let sexp_of_lazy_t = Minidebug_runtime.sexp_of_lazy_t
end

type requirement =
  | Skip
  | Required
  | Optional of { callback_if_missing : unit -> unit [@sexp.opaque] }
[@@deriving sexp_of]

(* The file is truncated at once, as before, but no descriptor outlives a call: the printer is
   dropped without a close, so a channel kept open across calls leaked one descriptor per artifact
   per compile -- three per lowered routine -- until a long test ran out of them
   (gh-ocannl-1784). *)
let output_to_build_file ?suffix ~extension name =
  if settings.output_debug_files_in_build_directory then (
    let path = routine_artifact_path ?suffix ~extension name in
    Stdio.Out_channel.with_file path ~f:(fun _ -> ());
    let print doc =
      Stdio.Out_channel.with_file ~append:true path ~f:(fun f ->
          PPrint.ToChannel.pretty 0.7 100 f doc)
    in
    Some print)
  else None

exception User_error of string

(* Whether the lines reached the debug trace: the block below is compiled out unless the build set
   [OCANNL_LOG_LEVEL_UTILS], and only its body sets [reached] (gh-ocannl-1999). Local to the call:
   the worker domains of [multidev_cc] deliver their routines' logs concurrently. *)
let%diagn_sexp log_trace_tree _logs =
  let reached = ref false in
  ([%log_block
     "trace tree";
     reached := true;
     let split_with_seps sep s =
       let tokens = Re.split_full sep s in
       List.map tokens ~f:(function `Text tok -> tok | `Delim sep -> Re.Group.get sep 0)
     in
     let header_sep =
       let open Re in
       compile (seq [ str " "; opt any; str "="; str " " ])
     in
     let sep s = String.concat ~sep:"\n" @@ String.split ~on:'$' s in
     let rec loop = function
       | [] -> []
       | line :: more when String.is_empty line -> loop more
       | "COMMENT: end" :: more -> more
       | comment :: more when String.is_prefix comment ~prefix:"COMMENT: " ->
           let more =
             [%log_entry
               sep @@ String.chop_prefix_exn ~prefix:"COMMENT: " comment;
               loop more]
           in
           loop more
       | source :: trace :: more when String.is_prefix source ~prefix:"# " ->
           (let source = sep @@ String.chop_prefix_exn ~prefix:"# " source in
            match split_with_seps header_sep @@ sep trace with
            | [] | [ "" ] -> [%log source]
            | header1 :: assign1 :: header2 :: body ->
                let header = String.concat [ header1; assign1; header2 ] in
                let body = String.concat body in
                let _message = Sexp.(List [ Atom header; Atom source; Atom body ]) in
                [%log (_message : Sexp.t)]
            | _ -> [%log source, trace]);
           loop more
       | _line :: more ->
           [%log sep _line];
           loop more
     in
     let rec loop_logs logs =
       let output = loop logs in
       if not (List.is_empty output) then
         [%log_block
           "TRAILING LOGS:";
           loop_logs output]
     in
     loop_logs _logs]);
  !reached

include Datatypes
module Cpu_topology = Cpu_topology

(* Re-exported rather than left as a bare sibling: [utils.ml] is the library's interface module, so
   [Utils.Atomic_file] is the only spelling a dependant can reach it by. *)
module Atomic_file = Atomic_file

(* Re-exported for the same reason (gh-ocannl-1558): the autotuner's co-tenant signal. *)
module Host_load = Host_load

type build_file_channel = { f_path : string; oc : Stdlib.out_channel; finalize : unit -> unit }

let open_build_file ?(suffix = "") ~extension name : build_file_channel =
  let f_path =
    if settings.output_debug_files_in_build_directory then
      routine_artifact_path ~suffix ~extension name
    else
      (* The kernel name cut as an owned artifact's is: a routine's name has no length limit, and a
         compiler names its own temporaries after the source, so an uncut name fails the compile
         with "File name too long" (gh-ocannl-1335). *)
      Stdlib.Filename.temp_file (library_kernel_name (name ^ suffix) ^ "_") extension
  in
  (* (try Stdlib.Sys.remove f_path with _ -> ()); *)
  let oc = Out_channel.open_text f_path in
  let finalize () =
    Stdio.Out_channel.flush oc;
    Stdio.Out_channel.close oc
  in
  { f_path; oc; finalize }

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

let capture_stdout_logs arg =
  if never_capture_stdout () || not (debug_log_from_routines ()) then arg ()
  else (
    (* Only a log line's prefix tells it from program output, and its absence the start of a
       line. *)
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
        (* Every descriptor taken so far is closed, and stdout restored once redirected, when a
           later step fails: a duplicate of the enclosing window's pipe left open would keep that
           window's reader from its end of file. *)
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
           before the reader is spawned: the reader made it itself, so when [arg] returned before
           the reader had run, [original_stdout_fd] was already closed, the [dup] failed with
           [EBADF] and the window lost every line it caught (gh-ocannl-1636). *)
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
          let text = Stdlib.Buffer.create 4096 in
          let logged entry = collected_logs_ref := entry :: !collected_logs_ref in
          let prefix = !captured_log_prefix in
          let chunk = Bytes.create 65536 in
          let rec read_all state =
            match Unix.read pipe_read_fd chunk 0 (Bytes.length chunk) with
            | 0 -> finish_reader ~prefix ~text ~logged state
            | read ->
                let state = ref state in
                for i = 0 to read - 1 do
                  state :=
                    feed_reader ~head:marker_head ~prefix ~text ~logged !state (Bytes.get chunk i)
                done;
                (* Forward program bytes to the original stdout immediately. *)
                Stdlib.Buffer.output_buffer orig_out text;
                Stdlib.flush orig_out;
                Stdlib.Buffer.clear text;
                read_all !state
            | exception Unix.Unix_error (EINTR, _, _) -> read_all state
          in
          try
            read_all { line = Between_lines; marker = None };
            Stdlib.Buffer.output_buffer orig_out text;
            (* Flushed here: the close below would hide a write that failed. *)
            Stdlib.flush orig_out;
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
          (* Stdout is the enclosing window's again (or the process's), so a window a processor
             opens nests in that one, not in this closed window. *)
          restore ();
          if not (Atomic.get reader_domain_failed) then (
            let captured_output =
              List.concat_map (List.rev !collected_logs_ref) ~f:(function
                | `Record logline -> [ logline ]
                | `Nested id -> Option.value (Hashtbl.find window.nested_records id) ~default:[])
            in
            Option.iter handoff ~f:(fun (outer, id) ->
                Hashtbl.set outer.nested_records ~key:id ~data:captured_output);
            (* Every processor runs before the first failure is raised: these lines are read
               once. *)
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
        result))

(** [routine_log_window ~drain launch] runs a logged CUDA or HIP routine's [launch] -- which
    registers the routine's log processor and launches its kernel -- so that, while
    [debug_log_to_stream_files] is on, the kernel's device-side [printf] never reaches stdout
    (gh-ocannl-1636). Those runtimes write a kernel's [printf] to process stdout at whichever
    synchronization point, later launch or blocking copy comes next, and only a
    [capture_stdout_logs] window hands the lines to the processor that writes the stream file. So
    outside every window it opens one around [launch] followed by [drain], the synchronization that
    empties the device's printf buffer, and every line of this launch is in the stream file when it
    returns. Inside a window of the calling domain it only runs [launch]: that window collects the
    lines, as before. Beside another domain's live window it raises: one capture window is live per
    process at a time, and only its own domain may use it. With the key off the lines are relogged
    through the debug trace, which needs the caller's window, as before -- and a default build
    compiles that trace out, so there the lines are dropped with {!log_debug_routine_logs}'s one
    notice (gh-ocannl-1999); [never_capture_stdout] still turns every capture off. *)
let routine_log_window ~drain launch =
  if Option.is_some (Stdlib.Domain.DLS.get current_capture_window) then launch ()
  else (
    refuse_other_domains_window ~what:"a logged launch";
    if not (get_global_flag ~default:false ~arg_name:"debug_log_to_stream_files") then launch ()
    else
      capture_stdout_logs (fun () ->
          launch ();
          drain ()))

(* Whether this process has said that it drops routine log lines (gh-ocannl-1999). *)
let routine_logs_dropped_noticed = Atomic.make false

let routine_logs_dropped_notice =
  "OCANNL notice: routine log lines are being dropped. debug_log_from_routines is on, but \
   debug_log_to_stream_files is off and this build's debug trace is compiled out \
   (OCANNL_LOG_LEVEL_UTILS was not set at build time). Set debug_log_to_stream_files=true to read \
   them in the log files directory. The kernels are still compiled for logging: serial and \
   unvectorized, formatting every line. This notice is printed once."

let log_debug_routine_logs ~log_contents ~stream_name =
  if get_global_flag ~default:false ~arg_name:"debug_log_to_stream_files" then
    let stream_file_name = diagn_log_file @@ stream_name ^ ".log" in
    Stdio.Out_channel.with_file stream_file_name ~append:true ~f:(fun oc ->
        List.iter log_contents ~f:(fun line -> Stdio.Out_channel.output_line oc line))
  else
    let traced = log_trace_tree log_contents in
    (* A default build compiles the trace out, so the lines end here, unread: say so, once, rather
       than leave the user looking for them (gh-ocannl-1999). *)
    if
      (not traced)
      && (not (List.is_empty log_contents))
      && Atomic.compare_and_set routine_logs_dropped_noticed false true
    then Stdio.eprintf "%s\n%!" routine_logs_dropped_notice

let log_debug_routine_file ~log_file_name ~stream_name =
  let log_contents = Stdio.In_channel.read_lines log_file_name in
  log_debug_routine_logs ~log_contents ~stream_name;
  Stdlib.Sys.remove log_file_name

let gcd a b =
  let rec loop a b = if b = 0 then a else loop b (a % b) in
  loop (abs a) (abs b)

let macos_platform_uuid registry =
  String.split_lines registry
  |> List.find_map ~f:(fun line ->
      match String.lsplit2 line ~on:'=' with
      | Some (name, value) when String.is_suffix (String.strip name) ~suffix:"\"IOPlatformUUID\"" ->
          Option.bind
            (String.chop_prefix (String.strip value) ~prefix:"\"")
            ~f:(fun value ->
              Option.bind (String.chop_suffix value ~suffix:"\"") ~f:(fun uuid ->
                  let uuid = String.lowercase uuid in
                  let parts = String.split uuid ~on:'-' in
                  if
                    Poly.equal (List.map parts ~f:String.length) [ 8; 4; 4; 4; 12 ]
                    && List.for_all parts
                         ~f:
                           (String.for_all ~f:(fun c ->
                                Char.is_digit c || Char.(c >= 'a' && c <= 'f')))
                    && String.exists uuid ~f:(fun c -> not (Char.equal c '0' || Char.equal c '-'))
                  then Some (Stdlib.Digest.to_hex (Stdlib.Digest.string uuid))
                  else None))
      | _ -> None)

(* Registry IDs are machine-scoped. macOS hardware UUID separates hosts with identical device names;
   the OS build adds observed metadata for the bundled Metal/dispatch runtime. *)
let query_macos_timing_environment () =
  let query path args =
    try
      let ch = Unix.open_process_args_in path args in
      let status = ref None in
      let output =
        Exn.protect
          ~f:(fun () -> Stdio.In_channel.input_all ch)
          ~finally:(fun () -> status := Some (Unix.close_process_in ch))
      in
      match !status with
      | Some (Unix.WEXITED 0) when not (String.is_empty (String.strip output)) ->
          Some (String.strip output)
      | _ -> None
    with Unix.Unix_error _ | Stdlib.Sys_error _ -> None
  in
  if not (Stdlib.Sys.file_exists "/usr/sbin/ioreg") then None
  else
    Option.bind
      (query "/usr/sbin/ioreg" [| "ioreg"; "-rd1"; "-c"; "IOPlatformExpertDevice" |])
      ~f:(fun registry ->
        Option.map (macos_platform_uuid registry) ~f:(fun host ->
            (host, query "/usr/bin/sw_vers" [| "sw_vers"; "-buildVersion" |])))

(* gh-ocannl-2791: a memo under a lock, not a [lazy]. The cc and Metal timing identities ask for it
   on whichever domain links or times, and a domain forcing a suspension another domain is still
   forcing (the [ioreg] query takes tens of milliseconds) raises [Lazy.Undefined]. *)
let macos_timing_environment =
  let lock = Stdlib.Mutex.create () and memo = Atomic.make None in
  fun () ->
    match Atomic.get memo with
    | Some environment -> environment
    | None ->
        Stdlib.Mutex.protect lock (fun () ->
            match Atomic.get memo with
            | Some environment -> environment
            | None ->
                let environment = query_macos_timing_environment () in
                Atomic.set memo (Some environment);
                environment)

(* The first line of procfs/sysfs version files identifies the driver or module. *)
let capability_file path =
  match Stdio.In_channel.with_file path ~f:(fun file -> Stdio.In_channel.input_line file) with
  | Some line ->
      let version = String.strip line in
      Option.some_if (not (String.is_empty version)) version
  | None -> None
  | exception Stdlib.Sys_error _ -> None

(** gh-ocannl-1038: the headers a C or C++ text includes by [#include <...>], in order -- the files
    {!capability_dir} fingerprints, read off the prelude a backend compiles with. *)
let included_headers text =
  String.split_lines text
  |> List.filter_map ~f:(fun line ->
      match String.chop_prefix (String.strip line) ~prefix:"#include" with
      | None -> None
      | Some rest -> (
          match String.lsplit2 (String.strip rest) ~on:'>' with
          | Some (spec, _) -> String.chop_prefix spec ~prefix:"<"
          | None -> None))

(** gh-ocannl-1038: a found directory as a host-capability record states it. Three things can move
    while the path a probe answered stays the same, and each must move the record:

    - where it resolves, appended after [=>] when that differs: a toolkit or SDK reached through a
      version-neutral symlink ([/usr/local/cuda], [/opt/rocm]) is upgraded by repointing the link;
    - whether the headers the backend compiles against are there at all, since some probes answer a
      configured path without looking inside it ([CUDA_PATH]): [(missing:<file>,...)] names the
      absent ones;
    - which headers they are, when all are present: a [#] and a digest of each one's size and
      modification time, since a distro package upgrades its headers in place under [/usr].

    [none] when the probe found nothing. *)
let capability_dir ~requires = function
  | None -> "none"
  | Some dir -> (
      let located =
        match Unix.realpath dir with
        | resolved when not (String.equal resolved dir) -> dir ^ "=>" ^ resolved
        | _ -> dir
        | exception (Unix.Unix_error _ | Stdlib.Sys_error _) -> dir
      in
      let stat file =
        try
          let st = Unix.stat (Stdlib.Filename.concat dir file) in
          Some (Printf.sprintf "%s:%d:%.0f" file st.Unix.st_size st.Unix.st_mtime)
        with Unix.Unix_error _ | Stdlib.Sys_error _ -> None
      in
      match List.filter requires ~f:(fun file -> Option.is_none (stat file)) with
      | [] ->
          let stamps = List.filter_map requires ~f:stat in
          located ^ "#"
          ^ String.prefix
              (Stdlib.Digest.to_hex (Stdlib.Digest.string (String.concat ~sep:"\n" stamps)))
              8
      | missing -> located ^ "(missing:" ^ String.concat ~sep:"," missing ^ ")")

let files_content_digest files =
  try
    Some
      (Stdlib.Digest.to_hex
         (Stdlib.Digest.string
            (String.concat
               (List.map files ~f:(fun file ->
                    file ^ "\000" ^ Stdlib.Digest.to_hex (Stdlib.Digest.file file) ^ "\n")))))
  with Stdlib.Sys_error _ -> None

external reraise : exn -> 'a = "%reraise"

(* gh-ocannl-2850: non-allocating cleanup combinators matching [Stdlib.Mutex.protect]'s [@inline
   never] + [%reraise] discipline so [Sys.Break] cannot skip cleanup between a body's exception and
   its cleanup action. *)
let[@inline never] rec finish_cleanup f =
  match f () with
  | () -> ()
  | exception exn ->
      finish_cleanup f;
      reraise exn

let[@inline never] protect_cleanup ~finally f =
  match f () with
  | result ->
      finish_cleanup finally;
      result
  | exception exn ->
      finish_cleanup finally;
      reraise exn

let[@inline never] with_acquired ~acquire ~release f =
  let resource = acquire () in
  match f resource with
  | result ->
      release resource;
      result
  | exception exn ->
      release resource;
      reraise exn
