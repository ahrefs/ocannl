(* Analyze OCaml warning-8 (partial-match) logs from a constructor-probe build and diff base vs head
   reports. See [Constructor_probe_lib] for the closed recognition boundary and
   [docs/agent-notes/build-and-test.md#types-before-scans] for the probe recipe. *)

open Base
open Stdio
module Lib = Constructor_probe_lib

let usage =
  "Usage:\n\
  \  dune exec tools/constructor_probe.exe -- report [--ctor NAME] [--root DIR] [--tsv] \
   [--allow-filtered] <log|->\n\
  \  dune exec tools/constructor_probe.exe -- diff <base.tsv> <head.tsv>"

let fail msg =
  eprintf "constructor_probe: %s\n" msg;
  Stdlib.exit 2

let read_path_or_stdin path =
  if String.equal path "-" then Ok (In_channel.input_all In_channel.stdin)
  else
    try Ok (In_channel.read_all path)
    with exn -> Error (Printf.sprintf "cannot read %s: %s" path (Exn.to_string exn))

let read_source ~root rel_path =
  let full =
    if Stdlib.Filename.is_relative rel_path then Stdlib.Filename.concat root rel_path else rel_path
  in
  try Ok (In_channel.read_all full) with exn -> Error (Exn.to_string exn)

let run_report args =
  let ctor = ref None in
  let root = ref "." in
  let tsv = ref false in
  let allow_filtered = ref false in
  let positional = ref [] in
  let rec parse = function
    | [] -> ()
    | "--ctor" :: name :: rest ->
        ctor := Some name;
        parse rest
    | "--ctor" :: [] -> fail "--ctor requires a constructor name"
    | "--root" :: dir :: rest ->
        root := dir;
        parse rest
    | "--root" :: [] -> fail "--root requires a directory path"
    | "--tsv" :: rest ->
        tsv := true;
        parse rest
    | "--allow-filtered" :: rest ->
        allow_filtered := true;
        parse rest
    | ("--help" | "-h") :: _ ->
        printf "%s\n" usage;
        Stdlib.exit 0
    | flag :: _ when String.is_prefix flag ~prefix:"-" && not (String.equal flag "-") ->
        fail (Printf.sprintf "unknown option %S\n%s" flag usage)
    | arg :: rest ->
        positional := arg :: !positional;
        parse rest
  in
  parse args;
  let log_path =
    match List.rev !positional with
    | [ p ] -> p
    | _ -> fail ("report requires exactly one log path (or - for stdin)\n" ^ usage)
  in
  match read_path_or_stdin log_path with
  | Error msg -> fail msg
  | Ok text -> (
      match Lib.build_report ?ctor:!ctor ~read_file:(read_source ~root:!root) text with
      | Error msg -> fail msg
      | Ok report ->
          let out =
            if !tsv then
              match Lib.render_tsv ~allow_filtered:!allow_filtered report with
              | Ok s -> s
              | Error msg -> fail msg
            else Lib.render_human report
          in
          Out_channel.output_string Out_channel.stdout out)

let run_diff args =
  match args with
  | [ ("--help" | "-h") ] ->
      printf "%s\n" usage;
      Stdlib.exit 0
  | [ base_path; head_path ] -> (
      let base_res =
        match read_path_or_stdin base_path with Error _ as e -> e | Ok s -> Lib.parse_tsv s
      in
      let head_res =
        match read_path_or_stdin head_path with Error _ as e -> e | Ok s -> Lib.parse_tsv s
      in
      match (base_res, head_res) with
      | Error msg, _ -> fail (Printf.sprintf "%s: %s" base_path msg)
      | _, Error msg -> fail (Printf.sprintf "%s: %s" head_path msg)
      | Ok base, Ok head ->
          let diff = Lib.diff_tsv ~base ~head in
          Out_channel.output_string Out_channel.stdout (Lib.render_diff diff))
  | _ -> fail ("diff requires exactly two TSV paths (<base.tsv> <head.tsv>)\n" ^ usage)

let () =
  match List.tl_exn (Array.to_list (Sys.get_argv ())) with
  | [] | [ ("--help" | "-h") ] ->
      printf "%s\n" usage;
      Stdlib.exit 0
  | "report" :: rest -> run_report rest
  | "diff" :: rest -> run_diff rest
  | cmd :: _ -> fail (Printf.sprintf "unknown subcommand %S\n%s" cmd usage)
