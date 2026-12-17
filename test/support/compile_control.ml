open Base
open Stdio

type result = Unix.process_status * string

let compile_file ?(prefix = "compile_control") ?(suffix = ".ml") ?(flags = []) ?(hidden_dirs = [])
    ~compiler ~include_dirs ~write () =
  let source = Stdlib.Filename.temp_file prefix suffix in
  let base = Stdlib.Filename.chop_suffix source suffix in
  let output = base ^ ".cmo" in
  let cmi = base ^ ".cmi" in
  Exn.protect
    ~f:(fun () ->
      write source;
      let ((status, _, _) as child) =
        Fresh_process.run ~exe:compiler
          ([ "-color"; "never"; "-w"; "-a" ] @ flags
          @ List.concat_map include_dirs ~f:(fun dir -> [ "-I"; dir ])
          @ List.concat_map hidden_dirs ~f:(fun dir -> [ "-H"; dir ])
          @ [ "-c"; "-o"; output; "-impl"; source ])
      in
      (status, Fresh_process.output child))
    ~finally:(fun () ->
      List.iter [ source; output; cmi ] ~f:(fun path ->
          if Stdlib.Sys.file_exists path then Stdlib.Sys.remove path))

let compile ?(prefix = "compile_control") ?flags ~compiler ~include_dirs code =
  compile_file ~prefix ~suffix:".ml" ?flags ~compiler ~include_dirs
    ~write:(fun path -> Out_channel.write_all path ~data:code)
    ()

(* The words of the log's text, punctuation and quoting dropped: how a release delimits a name is
   presentation (gh-ocannl-1223). *)
let words text =
  String.split_on_chars text ~on:[ ' '; '\t'; '\n'; '\r'; ':'; '"'; '.'; ','; '('; ')' ]
  |> List.filter ~f:(Fn.non String.is_empty)

let contains_run text run =
  let rec go = function
    | [] -> false
    | _ :: rest as ws -> List.is_prefix ws ~prefix:run ~equal:String.equal || go rest
  in
  go (words text)

let is_rejected ?(anywhere = false) ~expected (status, log) =
  let matched =
    if anywhere then contains_run log [ "Error" ] && contains_run log expected
    else contains_run log ("Error" :: expected)
  in
  Poly.equal status (Unix.WEXITED 2) && matched

let assert_compiles ~name (status, log) =
  let ok = Poly.equal status (Unix.WEXITED 0) in
  if not ok then eprintf "%s:\n%s\n" name log;
  Verdict.p name ok

let assert_rejected ?anywhere ~name ~expected ((_, log) as result) =
  let ok = is_rejected ?anywhere ~expected result in
  if not ok then eprintf "%s:\n%s\n" name log;
  Verdict.p name ok
