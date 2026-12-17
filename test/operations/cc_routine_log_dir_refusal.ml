(* ahrefs/ocannl#2712: Cc_backend.link_compiled's Log_file_name arm requires the log directory
   through [Utils.require_artifact_dir] so a regular file at [log_files] surfaces at link time as a
   [Sys_error] naming the directory.

   A logged cc kernel opens its log with C's [fopen], whose failure it skips silently. Without the
   link-time check, linking succeeded and the routine ran without logging, failing only later when
   [Utils.log_debug_routine_file] tried to read the missing file.

   The logged cc routine is lowered and compiled once via [Context.lower] and
   [Context.compile_lowered], then linked twice from the same compiled [Context.code]: 1.
   Obstruction leg: in a fresh directory with a regular file at [log_files], [Context.link] alone
   raises [Sys_error] naming [log_files/<prefix>]. Because [log_files] is a regular file, no
   artifact lock descriptor is opened there, so the fresh directory is removed cleanly on every
   platform. 2. Unobstructed control: in the test's own working directory, [Context.link] and
   [Context.run] succeed, compute the expected values, and deliver the routine's log lines to the
   backend's stream log file under [log_files/<prefix>/]. *)

open Base
open Ocannl.Operation.DSL_modules
module Train = Ocannl.Train
open Verdict.Claims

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
  let dir = Stdlib.Filename.temp_dir ~temp_dir:parent "cc_routine_log_dir_refusal" "" in
  Stdlib.Sys.chdir dir;
  Exn.protect
    ~finally:(fun () ->
      Stdlib.Sys.chdir parent;
      remove_tree dir)
    ~f

let is_directory d = try Stdlib.Sys.is_directory d with Sys_error _ -> false
let prefix = "cc_routine_log_dir_refusal"

(* [Utils] joins paths with [/] on every platform. *)
let prefixed = "log_files/" ^ prefix

let () =
  p "routine logging to stream files is active"
    (Utils.debug_log_from_routines ()
    && Utils.get_global_flag ~default:false ~arg_name:"debug_log_to_stream_files");
  Utils.with_stated_config [ ("build_files_prefix", prefix) ] @@ fun () ->
  let ctx0 = Context.cpu () in
  Tensor.unsafe_reinitialize ();
  let x = TDSL.ndarray [| 1.0; 2.0 |] ~label:[ "cc_rldr_x" ] ~output_dims:[ 2 ] () in
  let%op cc_rldr_y = x + 1.0 in
  let lowering = Context.lower ~name:"cc_rldr" ctx0 (Train.forward cc_rldr_y) Ir.Indexing.Empty in
  let code = Context.compile_lowered ctx0 lowering in
  in_fresh_dir (fun () ->
      Stdio.Out_channel.write_all "log_files" ~data:"";
      match Context.link code with
      | _ -> p "linking a logged cc routine with a regular file at log_files raises Sys_error" false
      | exception Sys_error msg ->
          p "linking a logged cc routine with a regular file at log_files raises Sys_error" true;
          p "the refusal names the log directory"
            (String.is_prefix msg ~prefix:("cannot create the artifacts directory " ^ prefixed)));
  if is_directory prefixed then
    Array.iter (Stdlib.Sys.readdir prefixed) ~f:(fun file ->
        if String.is_suffix file ~suffix:".log" then
          try Stdlib.Sys.remove (Stdlib.Filename.concat prefixed file) with Sys_error _ -> ());
  let ctx, routine = Context.link code in
  let ctx = Context.run ctx routine in
  Context.sync ctx;
  let got = Context.get_values ctx cc_rldr_y.Tensor.value in
  p_all2 "the unobstructed logged cc routine computes its values" got [| 2.0; 3.0 |] ~f:Float.equal;
  p "the unobstructed run creates log_files/<prefix>" (is_directory prefixed);
  let stream_lines =
    Stdlib.Sys.readdir prefixed |> Array.to_list
    |> List.filter ~f:(fun file ->
        String.is_prefix file ~prefix:(Context.backend_name ctx ^ "-")
        && String.is_suffix file ~suffix:".log")
    |> List.concat_map ~f:(fun f -> Stdio.In_channel.read_lines (Stdlib.Filename.concat prefixed f))
  in
  let y_name = Test_utils.Node_lookup.stable_name cc_rldr_y.Tensor.value in
  p_exists "the unobstructed run writes the routine's log lines to its stream file" stream_lines
    ~f:(String.is_substring ~substring:(y_name ^ "["))
