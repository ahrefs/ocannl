(* Resolves or copies a routine artifact from [build_files/<prefix>/] through
   [Utils.routine_artifact_lookup] so Dune golden-copy rules and shell callers never assemble
   [<routine><suffix><ext>] paths by hand (gh-ocannl-2549). A lookup: it creates and removes nothing
   in either artifact tree (gh-ocannl-2570). *)
open Base

let normalize_crlf s =
  let len = String.length s in
  let buf = Buffer.create len in
  let rec loop i =
    if i >= len then ()
    else if Char.equal s.[i] '\r' && i + 1 < len && Char.equal s.[i + 1] '\n' then (
      Buffer.add_char buf '\n';
      loop (i + 2))
    else (
      Buffer.add_char buf s.[i];
      loop (i + 1))
  in
  loop 0;
  Buffer.contents buf

let () =
  let suffix = ref "" in
  let ext = ref None in
  let routine = ref None in
  let copy_to = ref None in
  let normalize_eol_only = ref false in
  let usage =
    "routine_artifact --routine <name> [--suffix <s>] --ext <ext> [--copy-to <dst>] \
     [--normalize-eol-only] [--ocannl_<key>=<val>]"
  in
  let args = Array.to_list Stdlib.Sys.argv |> List.tl_exn in
  let rec parse = function
    | [] -> ()
    | "--routine" :: v :: rest ->
        routine := Some v;
        parse rest
    | "--suffix" :: v :: rest ->
        suffix := v;
        parse rest
    | "--ext" :: v :: rest ->
        ext := Some v;
        parse rest
    | "--copy-to" :: v :: rest ->
        copy_to := Some v;
        parse rest
    | "--normalize-eol-only" :: rest ->
        normalize_eol_only := true;
        parse rest
    | arg :: rest when Utils.cmdline_arg_is_config_key arg -> parse rest
    | arg :: _ -> failwith (Printf.sprintf "routine_artifact: unknown argument %S\n%s" arg usage)
  in
  parse args;
  let routine =
    Option.value_exn ~message:("routine_artifact: missing --routine\n" ^ usage) !routine
  in
  let extension = Option.value_exn ~message:("routine_artifact: missing --ext\n" ^ usage) !ext in
  let src = Utils.routine_artifact_lookup ~suffix:!suffix ~extension routine in
  match !copy_to with
  | None -> Stdio.print_endline src
  | Some dst ->
      let content = Stdio.In_channel.with_file ~binary:true src ~f:Stdio.In_channel.input_all in
      let content = if !normalize_eol_only then normalize_crlf content else content in
      Stdio.Out_channel.with_file ~binary:true dst ~f:(fun oc ->
          Stdio.Out_channel.output_string oc content)
