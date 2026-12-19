(* gh-ocannl-2940: every Perl and Python program under [tools/] compiles.

   [shell_scripts_parse] runs [bash -n] over shell scripts, which treats embedded heredocs as opaque
   data. Extracting those programs into standalone [tools/*.pl] and [tools/*.py] files lets this
   scan compile every one of them under [perl -c] and [python3 -m py_compile] in the
   [@test/operations/scans] tier, so a syntax error fails the scans before any harness runs.

   {1 Boundary}

   What this scan reads: every file under [tools/] with suffix [.pl] or [.py] delivered by its Dune
   rule's [(glob_files_rec ../../tools/*.pl)] and [(glob_files_rec ../../tools/*.py)] dependencies
   (derived from Dune's source tree, never a hand-maintained list). What it runs: - [perl -c --
   <path>] for each [.pl] file, with [PERL5OPT], [PERL5LIB], [PERLLIB] and [PERLOPT] cleared from
   the child environment; - [python3 -m py_compile <path>] for each [.py] file, with [PYTHONPATH],
   [PYTHONSTARTUP], [PYTHONWARNINGS] and [PYTHONPYCACHEPREFIX] cleared and [PYTHONPYCACHEPREFIX]
   pointed at a fresh temporary directory removed on exit so compilation never writes [__pycache__]
   into the source or build tree.

   What this scan deliberately does not do: it does not execute top-level program logic (note that
   [perl -c] still evaluates [use] and [BEGIN] blocks), does not scan files outside [tools/], does
   not check shell scripts ([shell_scripts_parse] owns those), and does not parse inline heredocs in
   scripts outside the scope of gh-ocannl-2940 ([affected-tests.sh], [test-run.sh]).

   Synthetic negative controls invoke this executable as a child over temporary fixtures holding a
   valid and a syntax-broken [.pl] and [.py] file plus an empty corpus, pinning that both compilers
   and both floors refuse failures loudly. *)

open Base
open Stdio

let base_dir = Test_scan.Dune_stanza_scan.base_dir
let repo_relative = Test_scan.Dune_stanza_scan.repo_relative
let perl_floor = 5
let python_floor = 10
let perl_cleared_vars = [ "PERL5OPT"; "PERL5LIB"; "PERLLIB"; "PERLOPT" ]
let python_cleared_vars = [ "PYTHONPATH"; "PYTHONSTARTUP"; "PYTHONWARNINGS"; "PYTHONPYCACHEPREFIX" ]
let perl_env = lazy (Fresh_process.strip_env_vars ~names:perl_cleared_vars (Unix.environment ()))

let python_env ~pycache_dir =
  let base = Fresh_process.strip_env_vars ~names:python_cleared_vars (Unix.environment ()) in
  Array.append base [| "PYTHONPYCACHEPREFIX=" ^ pycache_dir |]

let rec waitpid_eintr pid =
  match Unix.waitpid [] pid with
  | _, status -> status
  | exception Unix.Unix_error (Unix.EINTR, _, _) -> waitpid_eintr pid

let run_compiler ~env prog argv =
  let tmp = Stdlib.Filename.temp_file "ocannl_tools_compile" ".log" in
  let devnull = if Stdlib.Sys.win32 then "NUL" else "/dev/null" in
  Exn.protect
    ~finally:(fun () -> try Stdlib.Sys.remove tmp with _ -> ())
    ~f:(fun () ->
      let out = Unix.openfile tmp [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
      let inp = Unix.openfile devnull [ Unix.O_RDONLY ] 0o400 in
      let status =
        Exn.protect
          ~finally:(fun () ->
            Unix.close out;
            Unix.close inp)
          ~f:(fun () ->
            match Unix.create_process_env prog argv env inp out out with
            | pid -> Some (waitpid_eintr pid)
            | exception Unix.Unix_error _ -> None)
      in
      let output = String.strip (In_channel.read_all tmp) in
      match status with
      | None -> Error (Printf.sprintf "cannot invoke %s (not found on PATH)" prog)
      | Some (Unix.WEXITED 0) -> Ok ()
      | Some (Unix.WEXITED 127) ->
          Error
            (if String.is_empty output then Printf.sprintf "cannot invoke %s (exit 127)" prog
             else output)
      | Some (Unix.WEXITED n) ->
          Error (if String.is_empty output then Printf.sprintf "%s exited %d" prog n else output)
      | Some (Unix.WSIGNALED s) -> Error (Printf.sprintf "%s killed by signal %d" prog s)
      | Some (Unix.WSTOPPED s) -> Error (Printf.sprintf "%s stopped by signal %d" prog s))

let check_perl ~label path =
  match run_compiler ~env:(force perl_env) "perl" [| "perl"; "-c"; "--"; path |] with
  | Ok () -> true
  | Error msg ->
      eprintf "tools_scripts_compile: perl -c failed on %s:\n%s\n" label msg;
      false

let check_python ~pycache_dir ~label path =
  let env = python_env ~pycache_dir in
  match run_compiler ~env "python3" [| "python3"; "-m"; "py_compile"; path |] with
  | Ok () -> true
  | Error msg ->
      eprintf "tools_scripts_compile: python3 -m py_compile failed on %s:\n%s\n" label msg;
      false

let rec remove_tree path =
  match Unix.lstat path with
  | { Unix.st_kind = Unix.S_DIR; _ } ->
      Array.iter (Stdlib.Sys.readdir path) ~f:(fun entry ->
          remove_tree (Stdlib.Filename.concat path entry));
      Unix.rmdir path
  | _ -> Unix.unlink path
  | exception Unix.Unix_error _ -> ()

let is_tools_program rel =
  String.is_prefix rel ~prefix:"tools/"
  && (String.is_suffix rel ~suffix:".pl" || String.is_suffix rel ~suffix:".py")

let collect_entries ~workspace_root paths =
  let base = base_dir workspace_root in
  let seen = Hashtbl.create (module String) in
  List.iter paths ~f:(fun path ->
      let rel = repo_relative base path in
      if is_tools_program rel && not (Hashtbl.mem seen rel) then
        Hashtbl.set seen ~key:rel ~data:path);
  Hashtbl.to_alist seen |> List.sort ~compare:(fun (a, _) (b, _) -> String.compare a b)

let check_corpus ~enforce_floors entries =
  let pl_entries, py_entries =
    List.partition_tf entries ~f:(fun (rel, _) -> String.is_suffix rel ~suffix:".pl")
  in
  let pycache_dir = Stdlib.Filename.temp_dir "ocannl_pycache_" "" in
  Exn.protect
    ~finally:(fun () -> remove_tree pycache_dir)
    ~f:(fun () ->
      if enforce_floors then (
        printf "Perl programs compiled:\n";
        List.iter pl_entries ~f:(fun (rel, _) -> printf "  %s\n" rel);
        printf "Python programs compiled:\n";
        List.iter py_entries ~f:(fun (rel, _) -> printf "  %s\n" rel);
        printf "\n");
      if enforce_floors then (
        Verdict.p "the tools/*.pl glob meets its minimum file-count floor"
          (List.length pl_entries >= perl_floor);
        Verdict.p "the tools/*.py glob meets its minimum file-count floor"
          (List.length py_entries >= python_floor));
      Verdict.p_all "every tools/*.pl file compiles under perl -c" pl_entries
        ~f:(fun (label, path) -> check_perl ~label path);
      Verdict.p_all "every tools/*.py file compiles under python3 -m py_compile" py_entries
        ~f:(fun (label, path) -> check_python ~pycache_dir ~label path))

let run_controls () =
  let exe = Fresh_process.executable () in
  let fixture = Stdlib.Filename.temp_dir "ocannl_tools_compile_ctrl_" "" in
  Exn.protect
    ~finally:(fun () -> remove_tree fixture)
    ~f:(fun () ->
      let tools_dir = Stdlib.Filename.concat fixture "tools" in
      Unix.mkdir tools_dir 0o755;
      let write name data =
        let path = Stdlib.Filename.concat tools_dir name in
        Out_channel.write_all path ~data;
        "tools/" ^ name
      in
      let ok_pl = write "ok.pl" "use strict;\nuse warnings;\nmy $x = 1;\n" in
      let bad_pl = write "bad.pl" "use strict;\nmy $x = (\n" in
      let ok_py = write "ok.py" "def ok(x):\n    return x + 1\n" in
      let bad_py = write "bad.py" "def broken(:\n    pass\n" in
      let run_child mode files = Fresh_process.run ~exe ~cwd:fixture (mode :: "." :: files) in
      let passed label child =
        let ok = Fresh_process.matches ~exit:0 ~contains:[] child in
        if not ok then Fresh_process.report ~label child;
        ok
      in
      let refused label ~messages child =
        let ok = Fresh_process.matches ~exit:1 ~contains:messages child in
        if not ok then Fresh_process.report ~label child;
        ok
      in
      printf "\nSynthetic controls:\n";
      Verdict.p "valid tools/*.pl and tools/*.py fixtures pass compilation"
        (passed "valid fixtures" (run_child "--check-only" [ ok_pl; ok_py ]));
      Verdict.p "a syntax error in a tools/*.pl file is refused by perl -c"
        (refused "broken perl"
           ~messages:[ "perl -c failed on tools/bad.pl" ]
           (run_child "--check-only" [ ok_pl; bad_pl; ok_py ]));
      Verdict.p "a syntax error in a tools/*.py file is refused by python3 -m py_compile"
        (refused "broken python"
           ~messages:[ "python3 -m py_compile failed on tools/bad.py" ]
           (run_child "--check-only" [ ok_pl; ok_py; bad_py ]));
      Verdict.p "an empty glob fails both tools/*.pl and tools/*.py floor claims"
        (refused "empty glob"
           ~messages:
             [
               "the tools/*.pl glob meets its minimum file-count floor: false";
               "the tools/*.py glob meets its minimum file-count floor: false";
             ]
           (run_child "--scan-only" [])))

let () =
  match Array.to_list (Test_scan.Scan_argv.expand Stdlib.Sys.argv) with
  | _ :: "--check-only" :: workspace_root :: paths ->
      let entries = collect_entries ~workspace_root paths in
      check_corpus ~enforce_floors:false entries
  | _ :: "--scan-only" :: workspace_root :: paths ->
      let entries = collect_entries ~workspace_root paths in
      check_corpus ~enforce_floors:true entries
  | _ :: workspace_root :: paths ->
      let entries = collect_entries ~workspace_root paths in
      check_corpus ~enforce_floors:true entries;
      run_controls ();
      Test_scan.Refusal_control_manifest.print "tools_scripts_compile.ml"
  | _ ->
      eprintf "Usage: %s [--check-only|--scan-only] <workspace-root> <paths...|@filelist>\n"
        Stdlib.Sys.argv.(0);
      Stdlib.exit 2
