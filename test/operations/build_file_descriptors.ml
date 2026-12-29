(* Compiling with debug artifacts on holds no descriptor past the compile (gh-ocannl-1784). Every
   lowering writes [<name>-unoptimized.ll], [<name>.ll] and [<name>.cd] through
   [Utils.output_to_build_file], whose channel was opened eagerly and never closed: three
   descriptors per routine, which a long test such as [schedule_mma_matmul] ran out of under a
   256-descriptor limit (an ssh shell on macOS). The claim counts this process's open descriptors
   across N compiles of one routine shape; the negative control leaks one descriptor per step
   through the same counter and bound ([Test_utils.Descriptors], shared with [schedule_mma_matmul]'s
   whole-run claim), so a counter that cannot see growth cannot pass the claim.

   The source artifact's writer, [Ir.C_syntax.write_source_artifact], closes its descriptor on a
   failed write as well: a full disk, stood in for by [/dev/full], may refuse many of them. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module Asgns = Ir.Assignments

let () = Utils.settings.output_debug_files_in_build_directory <- true

open Verdict.Claims

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let compiles = 8

module Descriptors = Test_utils.Descriptors

(* One routine shape, a fresh routine (and so fresh artifact files) per call; answers its name. *)
let compile_one ctx i =
  let x = TDSL.range 7 ~label:[ Printf.sprintf "fd_x%d" i ] in
  let%op y = (x *. 2.) + 1. in
  let comp = Train.forward y in
  let name = Asgns.get_name_exn comp.Asgns.asgns in
  let ctx, (_ : Context.routine) = Context.compile ctx comp Ir.Indexing.Empty in
  (ctx, name)

let () =
  Stdio.eprintf "build_file_descriptors: backend=%s (not part of the golden)\n%!" backend_name;
  let leg =
    Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32) ~on:"windows (no /dev/fd)"
      ()
  in
  Test_utils.Generated.init ~backend_name;
  (* Warm-up: backend start-up, the artifact directory's lock and the first compile's lazily opened
     driver state stay open for the process's lifetime, and are not per-compile growth. *)
  let ctx, (_ : string) = compile_one (Context.auto ()) 0 in
  let before = Descriptors.count () in
  let names = ref [] in
  let (_ : Context.t) =
    List.fold
      (List.range 1 (compiles + 1))
      ~init:ctx
      ~f:(fun ctx i ->
        let ctx, name = compile_one ctx i in
        names := name :: !names;
        ctx)
  in
  let growth = Descriptors.count () - before in
  Stdio.eprintf "%d compiles grew open descriptors by %d (not part of the golden)\n%!" compiles
    growth;
  in_legf ~leg "%d compiles with debug artifacts on grow open descriptors by fewer than %d" compiles
    (Descriptors.bound ~compiles) (fun label -> p label (Descriptors.within_bound ~compiles growth));
  (* The fix must not stop the artifacts being written: each one holds its routine's code. *)
  p_all "every compile's optimized .ll artifact names its routine" !names ~f:(fun name ->
      String.is_substring (Test_utils.Generated.read ~ext:".ll" name) ~substring:name);
  p_all "every compile's .cd artifact is written" !names ~f:(fun name ->
      not (String.is_empty (Test_utils.Generated.read ~ext:".cd" name)));
  (* Negative control: one channel kept open per compile, a count written here rather than read off
     the bound, so the counter must see it and the bound must reject it. *)
  in_legf ~leg "negative control: %d leaking writes break the bound of %d compiles" compiles
    compiles (fun label ->
      p label (not (Descriptors.within_bound ~compiles (Descriptors.leak_growth compiles))))

(* Linux's [/dev/full] opens, and refuses every byte: a short source at the flush, one past the
   channel's buffer already at the write. *)
let () =
  let leg =
    Verdict.leg ~aggregation:`Environment
      ~when_:(Stdlib.Sys.file_exists "/dev/full")
      ~on:"a host without /dev/full" ()
  in
  let name = "fd_full_disk" in
  let facts = Ir.Backend_intf.cc_facts in
  let refused source =
    match Ir.C_syntax.write_source_artifact facts ~name source with
    | (_ : string option) -> false
    | exception Sys_error _ -> true
  in
  in_leg ~leg "a source artifact the disk refuses raises and leaves no descriptor open"
    (fun label ->
      (* A write that succeeds names the artifact, whose place the full device then takes. *)
      let path = Option.value_exn (Ir.C_syntax.write_source_artifact facts ~name "probe") in
      Stdlib.Sys.remove path;
      Unix.symlink "/dev/full" path;
      Exn.protect
        ~finally:(fun () -> Stdlib.Sys.remove path)
        ~f:(fun () ->
          p_all label
            [ 10; 1 lsl 20 ]
            ~f:(fun length ->
              let source = String.make length 'x' in
              let before = Descriptors.count () in
              let refusals = List.count (List.range 0 compiles) ~f:(fun _ -> refused source) in
              refusals = compiles && Descriptors.count () = before)))
