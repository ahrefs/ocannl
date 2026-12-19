(** Shared scratch-tree creation and recursive removal helpers (audit TS-3, ahrefs/ocannl#2939).

    Depends only on [Stdlib] and [Unix] so both [Test_utils] ([package neural_nets_lib]) and
    [(package arrayjit)] test drivers (via a Dune [(copy_files ...)] stanza) share one recursive
    implementation. *)

(** [remove_tree path] recursively removes [path] and its descendants on a best-effort basis without
    following symbolic links.

    {b Destination kinds (closed).} Inspected through [Unix.lstat]:
    - absent or unstat-able path ([Unix.Unix_error]): no-op;
    - directory ([Unix.S_DIR]): on POSIX, best-effort [Unix.chmod path 0o700] so read-only test
      directories can be traversed and emptied, recursively removes children, then best-effort
      [Unix.rmdir] (ignoring errors such as open Windows lock descriptors);
    - regular file ([Unix.S_REG]): best-effort [Unix.chmod path 0o600] (so read-only fixtures such
      as Git object files can be unlinked on POSIX and Windows alike) followed by best-effort
      [Unix.unlink];
    - any other entry kind (symbolic link [S_LNK] — never followed and never [chmod]ed, FIFO
      [S_FIFO], socket [S_SOCK], block/character device [S_BLK]/[S_CHR]): best-effort [Unix.unlink].
*)
let rec remove_tree path =
  match Unix.lstat path with
  | exception Unix.Unix_error _ -> ()
  | { Unix.st_kind = Unix.S_DIR; _ } -> (
      (if not Sys.win32 then try Unix.chmod path 0o700 with Unix.Unix_error _ -> ());
      let entries = try Sys.readdir path with Sys_error _ -> [||] in
      Array.iter (fun entry -> remove_tree (Filename.concat path entry)) entries;
      try Unix.rmdir path with Unix.Unix_error _ -> ())
  | { Unix.st_kind = Unix.S_REG; _ } -> (
      (try Unix.chmod path 0o600 with Unix.Unix_error _ -> ());
      try Unix.unlink path with Unix.Unix_error _ -> ())
  | _ -> ( try Unix.unlink path with Unix.Unix_error _ -> ())

let split_path_components path =
  let len = String.length path in
  let rec go acc start i =
    if i >= len then List.rev (String.sub path start (i - start) :: acc)
    else
      match path.[i] with
      | '/' | '\\' -> go (String.sub path start (i - start) :: acc) (i + 1) (i + 1)
      | _ -> go acc start (i + 1)
  in
  go [] 0 0

(** [with_tree ?prefix files f] writes [files], each a relative path and its contents, under a fresh
    temporary directory, applies [f] to that directory, and removes the whole tree afterwards via
    {!remove_tree} (including if setup or [f] raises).

    {b Destination kinds (closed).} Every target path is created inside the fresh temporary
    directory as a new regular file (with intermediate directories created at [0o755]). Paths that
    are non-relative, empty, or contain a [".."] component are refused with [Invalid_argument]
    before any file is written. *)
let with_tree ?(prefix = "ocannl_tree") files f =
  let has_parent_component path =
    List.exists (String.equal Filename.parent_dir_name) (split_path_components path)
  in
  List.iter
    (fun (path, _) ->
      if String.length path = 0 || (not (Filename.is_relative path)) || has_parent_component path
      then invalid_arg ("Test_utils.with_tree: not a relative path inside root: " ^ path))
    files;
  let root = Filename.temp_dir prefix "" in
  Fun.protect
    ~finally:(fun () -> remove_tree root)
    (fun () ->
      let rec directories path =
        let parent = Filename.dirname path in
        if String.equal parent Filename.current_dir_name || String.equal parent path then []
        else parent :: directories parent
      in
      let made =
        List.concat_map (fun (path, _) -> directories path) files
        |> List.sort_uniq String.compare
        (* Parents before children: a parent is the shorter path. *)
        |> List.sort (fun a b -> Int.compare (String.length a) (String.length b))
      in
      List.iter
        (fun dir ->
          try Unix.mkdir (Filename.concat root dir) 0o755
          with Unix.Unix_error (Unix.EEXIST, _, _) -> ())
        made;
      List.iter
        (fun (path, data) ->
          let oc = open_out_bin (Filename.concat root path) in
          match output_string oc data with
          | () -> close_out oc
          | exception exn ->
              close_out_noerr oc;
              raise exn)
        files;
      f root)
