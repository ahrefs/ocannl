(* gh-ocannl-2793: a Ctrl-C while a cc compile starts or reaps its per-unit compilers propagates,
   and leaves no compiler running and no temporary behind.

   A routine of three materialized nests is compiled split ([Cc_backend.with_split_settings]: every
   nest its own part, up to three translation units, each by its own compiler process). Each sweep
   raises [Sys.Break] at each sampled allocation inside [Unix.open_process_out] (a compiler
   starting), or inside [Unix.close_process_out] (one being reaped), in turn, one compile per point,
   in a private temp directory. Claimed for every point: the [Break] escapes the compile, every
   compiler it started has been reaped, and the temp directory gains nothing. A handler that
   converts the [Break] into a failed unit fails the first; a compile that propagates it without
   reaping the compilers already started, or without removing the objects, logs and sources it
   prepared, fails the others.

   The boundary: a [Break] inside [Unix.open_process_out] after it has started the process and
   before it returns the channel leaves a compiler nothing outside the standard library knows of. A
   run interrupted there may leave that process and the files it writes, and is not counted against
   the last claim (the count goes to stderr).

   Off Unix a compile is one unit ([cc_compile_jobs] is always 1 there), so the sweeps are gated off
   Windows. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Sweep = Interrupt_sweep
module Cc_backend = Context.Cc_backend

let split_leg =
  Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32)
    ~on:"windows (a cc compile is one translation unit)" ()

let snapshot directory =
  Stdlib.Sys.readdir directory |> Array.to_list |> List.sort ~compare:String.compare

(* No child of this process is left running or unreaped. *)
let no_children () =
  match Unix.waitpid [ Unix.WNOHANG ] (-1) with
  | exception Unix.Unix_error (Unix.ECHILD, _, _) -> true
  | _ -> false

let run directory =
  let ctx = Context.cpu () in
  let x = TDSL.range 16 in
  let%op a = 2. *. x in
  let%op b = a + 1. in
  let%op c = b *. b in
  List.iter [ a; b; c ] ~f:(fun t -> Train.set_materialized t.Tensor.value);
  let comp = Train.forward c in
  let compiles = ref 0 in
  (* A fresh name per compile: the kernel's name is in its source, so no compile is a cache hit. *)
  let compile () =
    Int.incr compiles;
    let name = Printf.sprintf "irq_%d_%d" (Unix.getpid ()) !compiles in
    Cc_backend.with_split_settings { part_weight = 1; jobs = 3; unit_min_bytes = 0 } (fun () ->
        ignore (Context.compile ~name ctx comp Ir.Indexing.Empty : Context.t * Context.routine))
  in
  (* One compile first: whatever the first compile of a process creates for good is there before the
     snapshot. *)
  compile ();
  let before = snapshot directory in
  (* The one window no caller can close: [Unix.open_process_out] has started the process and is
     still registering it ([Unix.open_proc]'s registration, [Hashtbl.add]), so the process exists
     and its channel was never returned. A [Break] there leaves a compiler the compile cannot know
     of. *)
  let unhanded frames =
    List.exists frames ~f:(fun f ->
        String.equal f "Unix.open_proc.(fun)" || String.equal f "Stdlib__Hashtbl.add")
  in
  let excused = ref 0 in
  let clean ~fired_at =
    let children = no_children () in
    (* Whatever this run left is cleared before the next, so each run is judged on its own. *)
    (try
       while true do
         ignore (Unix.waitpid [] (-1) : int * Unix.process_status)
       done
     with Unix.Unix_error _ -> ());
    let added =
      List.filter (snapshot directory) ~f:(fun f -> not (List.mem before f ~equal:String.equal))
    in
    List.iter added ~f:(fun f -> Stdlib.Sys.remove (Stdlib.Filename.concat directory f));
    let clean = children && List.is_empty added in
    if (not clean) && unhanded fired_at then (
      Int.incr excused;
      true)
    else clean
  in
  let units_before = Cc_backend.translation_units_compiled () in
  let sweep within = lazy (Sweep.run ~within ~after:clean compile) in
  let starting = sweep (Sweep.in_function "Unix.open_process_out")
  and reaping = sweep (Sweep.in_function "Unix.close_process_out") in
  let in_compile_pipeline = function
    | frame :: _ ->
        String.is_substring frame ~substring:"Cc_backend.compile_source"
        || String.is_substring frame ~substring:"Cc_backend.c_compile_and_load"
        || String.is_substring frame ~substring:"Cc_backend.compilation_copy"
        || String.is_substring frame ~substring:"Cc_backend.load_retrying_signing_refusal"
    | [] -> false
  in
  let split_pipeline = sweep in_compile_pipeline in
  let single_compile () =
    Int.incr compiles;
    let name = Printf.sprintf "irq_single_%d_%d" (Unix.getpid ()) !compiles in
    Utils.with_stated_config
      [ ("cc_parallel_grid", "none") ]
      (fun () ->
        Cc_backend.with_split_settings { part_weight = 0; jobs = 1; unit_min_bytes = 0 } (fun () ->
            ignore (Context.compile ~name ctx comp Ir.Indexing.Empty : Context.t * Context.routine)))
  in
  let single_pipeline = Sweep.run ~within:in_compile_pipeline ~after:clean single_compile in
  Sweep.report "single-unit compile pipeline" single_pipeline;
  p "single-unit compile pipeline: uninterrupted, the compile succeeds"
    (Result.is_ok single_pipeline.Sweep.uninterrupted);
  p "single-unit compile pipeline: a Break at each of its sampled allocations escapes the compile"
    (Sweep.escapes single_pipeline);
  p "single-unit compile pipeline: every interrupted compile left no file behind"
    (single_pipeline.Sweep.unclean = 0);
  List.iter
    [
      ("a compiler starting", starting);
      ("a compiler being reaped", reaping);
      ("split compile pipeline", split_pipeline);
    ]
    ~f:(fun (what, result) ->
      in_legf ~leg:split_leg "%s: uninterrupted, the compile succeeds" what (fun label ->
          p label (Result.is_ok (Lazy.force result).Sweep.uninterrupted));
      in_legf ~leg:split_leg "%s: a Break at each of its sampled allocations escapes the compile"
        what (fun label ->
          let r = Lazy.force result in
          Sweep.report what r;
          p label (Sweep.escapes r));
      in_legf ~leg:split_leg
        "%s: every interrupted compile reaped its compilers and left no file, the process the \
         standard library had not yet handed back aside"
        what (fun label -> p label ((Lazy.force result).Sweep.unclean = 0)));
  in_leg ~leg:split_leg "the compiles were split into several translation units" (fun label ->
      p label (Cc_backend.translation_units_compiled () - units_before >= 2));
  if not Stdlib.Sys.win32 then
    Stdio.eprintf
      "%d interrupted compiles left a process the standard library had not handed back (not part \
       of the golden)\n\
       %!"
      !excused

let () =
  let original = Stdlib.Filename.get_temp_dir_name () in
  let dir = Stdlib.Filename.temp_file "ocannl-irq-" "" in
  Stdlib.Sys.remove dir;
  Unix.mkdir dir 0o700;
  Stdlib.Filename.set_temp_dir_name dir;
  Exn.protect
    ~f:(fun () -> run dir)
    ~finally:(fun () ->
      Stdlib.Filename.set_temp_dir_name original;
      let rec remove_tree path =
        if Stdlib.Sys.is_directory path then (
          Array.iter (Stdlib.Sys.readdir path) ~f:(fun entry ->
              remove_tree (Stdlib.Filename.concat path entry));
          Unix.rmdir path)
        else Stdlib.Sys.remove path
      in
      remove_tree dir)
