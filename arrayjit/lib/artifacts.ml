(* Configuration is resolved before these startup flags are read. Each tree is cleaned on its first
   write, so a read-only lookup cannot delete a previous run's artifacts. *)
open Base
open Config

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
  let mutex = Stdlib.Mutex.create ()

  (* [Not_taken]: for want of access or of descriptors, say, so another process may hold it. *)
  type held = Held of Unix.file_descr | No_locks | Not_taken

  let holds : (string, held) Hashtbl.t = Hashtbl.create (module String)

  (* With this process's id: POSIX does not carry record locks across [fork], so a forked child,
     inheriting the table, takes the lock afresh. *)
  let key ~scope base = Printf.sprintf "%d:%s" (os_process_id ()) (path_in ~scope base)

  let hold ~scope base =
    let key = key ~scope base in
    Stdlib.Mutex.protect mutex (fun () ->
        if not (Hashtbl.mem holds key) then
          let fd =
            try
              let fd =
                (* A shared lock needs only read access: an account that cannot write another's lock
                   file still holds it. *)
                try open_ ~scope base
                with Unix.Unix_error ((Unix.EACCES | Unix.EPERM), _, _) ->
                  Unix.openfile (path_in ~scope base) [ Unix.O_RDONLY; Unix.O_CLOEXEC ] 0
              in
              try
                Unix.lockf fd Unix.F_RLOCK 0;
                Held fd
              with Unix.Unix_error (error, _, _) -> (
                Unix.close fd;
                match error with
                | Unix.ENOLCK | Unix.EOPNOTSUPP | Unix.ENOSYS | Unix.EINVAL -> No_locks
                | _ -> Not_taken)
            with Unix.Unix_error _ -> Not_taken
          in
          Hashtbl.set holds ~key ~data:fd)

  (* Runs [f] while no other process holds the lock of [base], and not at all while one does. The
     lock this process holds is made exclusive without waiting, through the descriptor that holds it
     (a second one would drop it on closing), and shared again whatever [f] does: a sibling that is
     starting waits for it in {!hold}. A refused conversion leaves the shared lock as it was. Any
     refusal counts as a sibling, one for a descriptor opened read-only too, and so does a lock this
     process could not take.

     Unprotected where the file system has no locks, and on Windows, where the conversion is
     expected to be refused even without a sibling (untested): [f] runs whether or not a sibling
     does. *)
  let unless_sibling ~scope base f =
    hold ~scope base;
    Stdlib.Mutex.protect mutex (fun () ->
        match Hashtbl.find_exn holds (key ~scope base) with
        | Held fd when not Sys.win32 -> (
            match Unix.lockf fd Unix.F_TLOCK 0 with
            | () -> Exn.protect ~f ~finally:(fun () -> Unix.lockf fd Unix.F_RLOCK 0)
            | exception Unix.Unix_error _ -> ())
        | Not_taken when not Sys.win32 -> ()
        | Held _ | No_locks | Not_taken -> f ())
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

(* What the cleanup keeps: the lock files, and the kept libraries of a running owner. *)
let keep_artifact fname =
  String.is_suffix fname ~suffix:Artifacts_lock.suffix
  || Option.exists (parse_kept_library_name fname) ~f:library_owner_running

(* Answers whether [dirname] is gone: a directory keeping something stays. The cleanup's own root is
   emptied but kept ([~keep_root]): a concurrent process of the same executable may already hold a
   path inside it that it has yet to write -- a kept library its compiler is about to link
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
              | Some Unix.S_REG when keep_artifact fname -> false
              | Some _ | None -> (
                  (* Regular file, symlink (to file or dir), socket, etc.: unlink the entry, do not
                     follow. *)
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

(* Empties [root] under the exclusive side of [base]'s artifact lock, taken without waiting. A lock
   that is held means a running sibling, and then nothing is removed (gh-ocannl-1335): the cleanup
   cannot tell the sibling's ownerless artifacts -- debug sources, logs -- from a finished run's,
   and not even an owner-named artifact whose owner looks gone is safe, since the lock reaches
   across PID namespaces (containers sharing the directory) where liveness does not. The stale ones
   go at the next cleanup that finds no sibling. A lock that cannot be taken at all -- no lock file
   can be created, or the file system has no locks -- leaves the cleanup as it was before:
   owner-named artifacts of running owners stay, everything else goes. *)
let remove_root ~scope ~base root =
  let force_clean_up = force_clean_up_artifacts_on_startup in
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
            (* A lock file another account created, which this one cannot open for writing: whoever
               shares the directory may hold it, so take it as held. *)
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

(* [remove_scoped_artifacts_dir base] empties this process's directory of the artifact tree [base]
   (gh-ocannl-1335's lock permitting). Called once per process and tree, by {!artifacts_tree_gate},
   when the matching [clean_up_*_on_startup] is set. *)
let remove_scoped_artifacts_dir ~scope base =
  (* Cleanup is scoped to this process's own subdirectory (see [artifacts_subdir]), so a starting
     test cannot delete the in-flight artifacts of a concurrently running one. If the artifact root
     itself is a symlink, skip the scoped cleanup rather than follow it: appending the subdirectory
     would resolve through the link, deleting files outside the working tree. *)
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

(** [remove_build_files ~f] removes the files of {!build_files_dir} whose names satisfy [f], unless
    another process that writes there is running: they may be its own ({!Artifacts_lock}). *)
let remove_build_files ~f =
  let scope = artifacts_subdir () in
  let dir = build_files_dir () in
  Artifacts_lock.unless_sibling ~scope "build_files" (fun () ->
      try
        Array.iter (Stdlib.Sys.readdir dir) ~f:(fun file ->
            if f file then try Stdlib.Sys.remove (filename_concat dir file) with Sys_error _ -> ())
      with Sys_error _ -> ())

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

module For_debug_log = struct
  let artifacts_subdir = artifacts_subdir
  let log_file_in = log_file_in
end
