open Base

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
