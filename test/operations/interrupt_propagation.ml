(* gh-ocannl-2793: a handler around a parse or a best-effort file step names the exception it means,
   so an interrupt delivered inside it propagates instead of reading as that step's failure.

   [Interrupt_sweep.run] raises [Sys.Break] at each sampled allocation of a call in turn. The claim,
   per site: wherever the [Break] lands, it escapes the call. A catch-all around the parse or the
   file step turns a [Break] raised inside it into the step's own answer (a [User_error] refusal,
   [None], [()], [false]), which fails the claim. Each site is driven through its failing branch,
   where the failure's own allocations, and the raise of its exception from C, fall inside the
   handler's scope.

   The sweep counts depend on the compiler and the platform, so they go to stderr. *)

open Base
open Verdict.Claims
module Sweep = Interrupt_sweep

(* Forced by the first claim that reads it, so a closed leg runs no sweep. *)
let sweep_result site f =
  lazy
    (let result = Sweep.run f in
     Sweep.report site result;
     result)

let branch_claim site = site ^ ": uninterrupted, the call takes its expected branch"
let escape_claim site = site ^ ": a Break at each of its sampled allocations escapes the call"

let claim_sweep site f ~uninterrupted =
  let result = sweep_result site f in
  p (branch_claim site) (uninterrupted (Lazy.force result).Sweep.uninterrupted);
  p (escape_claim site) (Sweep.escapes (Lazy.force result))

let refuses = function Error (Utils.User_error _) -> true | _ -> false
let refuses_config = function Error (Utils.Invalid_config_value _) -> true | _ -> false

(* --- the autotune config parses --- *)

let () =
  Utils.with_stated_config
    [ ("tune_flip_profit_margin", "fast") ]
    (fun () ->
      claim_sweep "flip margin, malformed"
        (fun () -> Autotune.flip_abandon_ratio ())
        ~uninterrupted:refuses_config);
  claim_sweep "rate override, malformed"
    (fun () -> Autotune.parse_rate ~key:"model_issue_rate" ~what:"rate" "fast")
    ~uninterrupted:refuses;
  claim_sweep "cache capacity, malformed"
    (fun () -> Autotune.cache_capacity_of_string "fast")
    ~uninterrupted:refuses

(* Windows has no execute bit for [access] to refuse, and creating a symbolic link there takes a
   privilege a test cannot assume. *)
let posix_leg =
  Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32)
    ~on:"windows (no execute bit, no unprivileged symbolic link)" ()

let in_posix_leg site f ~uninterrupted =
  let result = sweep_result site f in
  in_leg ~leg:posix_leg (branch_claim site) (fun label ->
      p label (uninterrupted (Lazy.force result).Sweep.uninterrupted));
  in_leg ~leg:posix_leg (escape_claim site) (fun label ->
      p label (Sweep.escapes (Lazy.force result)))

let scratch_dir prefix =
  let dir = Stdlib.Filename.temp_file prefix "" in
  Stdlib.Sys.remove dir;
  Unix.mkdir dir 0o700;
  dir

(* --- the cc backend's executable lookup: [stat] and [access] refusals --- *)

let () =
  let unresolved = function
    | Ok identity -> String.is_prefix identity ~prefix:"unresolved:"
    | Error _ -> false
  in
  let dir = scratch_dir "ocannl_interrupt_lookup_" in
  (* Quoted, as one command token: the lookup splits a command at unquoted whitespace, which a
     temporary directory can contain. *)
  let missing = Stdlib.Filename.concat dir "absent_cc" in
  claim_sweep "executable lookup, missing file"
    (fun () -> Context.Cc_backend.compiler_executable_identity (Stdlib.Filename.quote missing))
    ~uninterrupted:unresolved;
  (* A regular file without the execute bit: [stat] succeeds and [access] refuses. *)
  let plain = Stdlib.Filename.concat dir "plain_cc" in
  Stdio.Out_channel.write_all plain ~data:"";
  Unix.chmod plain 0o600;
  in_posix_leg "executable lookup, non-executable file"
    (fun () -> Context.Cc_backend.compiler_executable_identity (Stdlib.Filename.quote plain))
    ~uninterrupted:unresolved;
  Stdlib.Sys.remove plain;
  Unix.rmdir dir

(* --- the stale-staging sweep behind every atomic publication ([Atomic_file.cleanup_stale]) --- *)

(* A name the sweep owns: [<stem>.ocannl-stage.<pid>.<counter>.<nonce>], fixed-width hex. *)
let staging_name stem =
  stem ^ Utils.Atomic_file.staging_infix ^ "00000001.00000002.0000000000000003"

let () =
  let swept = function Ok () -> true | Error _ -> false in
  let dir = scratch_dir "ocannl_interrupt_sweep_" in
  (* [readdir] refuses a directory that is not there. *)
  claim_sweep "staging sweep, missing directory"
    (fun () -> Utils.Atomic_file.cleanup_stale (Stdlib.Filename.concat dir "absent"))
    ~uninterrupted:swept;
  p "the staging-name fixture is one the sweep owns"
    (Utils.Atomic_file.is_staging_file (staging_name "fixture"));
  (* A staging-named entry [stat] cannot follow: a dangling symbolic link. *)
  let dangling_dir = Stdlib.Filename.concat dir "dangling" in
  Unix.mkdir dangling_dir 0o700;
  let link = Stdlib.Filename.concat dangling_dir (staging_name "link") in
  if not Stdlib.Sys.win32 then Unix.symlink (Stdlib.Filename.concat dir "nowhere") link;
  in_posix_leg "staging sweep, entry it cannot stat"
    (fun () -> Utils.Atomic_file.cleanup_stale dangling_dir)
    ~uninterrupted:swept;
  (* A stale staging-named entry [remove] refuses: a directory, last changed at the epoch. *)
  let stale_dir = Stdlib.Filename.concat dir "stale" in
  Unix.mkdir stale_dir 0o700;
  let entry = Stdlib.Filename.concat stale_dir (staging_name "entry") in
  Unix.mkdir entry 0o700;
  Unix.utimes entry 1. 1.;
  claim_sweep "staging sweep, stale entry it cannot remove"
    (fun () -> Utils.Atomic_file.cleanup_stale stale_dir)
    ~uninterrupted:(fun outcome -> swept outcome && Stdlib.Sys.file_exists entry);
  Unix.rmdir entry;
  Unix.rmdir stale_dir;
  if not Stdlib.Sys.win32 then Stdlib.Sys.remove link;
  Unix.rmdir dangling_dir;
  Unix.rmdir dir

(* --- the cc probes' temporaries ([Cc_toolchain.with_temporaries]) --- *)

(* Three entries: two files, and between them a directory, which the cleanup's [remove] refuses --
   the raise of that refusal from C is a point inside the cleanup itself. Swept: the allocations the
   cc toolchain's own code makes, acquiring the slots and cleaning up. After every interrupted run
   both files must be gone. *)
let () =
  let dir = scratch_dir "ocannl_interrupt_temps_" in
  let path name = Stdlib.Filename.concat dir name in
  Unix.mkdir (path "refused") 0o700;
  let acquire temp =
    ignore
      (temp (fun () ->
           Stdio.Out_channel.write_all (path "first") ~data:"";
           path "first")
        : string);
    ignore (temp (fun () -> path "refused") : string);
    ignore
      (temp (fun () ->
           Stdio.Out_channel.write_all (path "last") ~data:"";
           path "last")
        : string)
  in
  let files_gone ~fired_at:_ =
    let gone =
      (not (Stdlib.Sys.file_exists (path "first"))) && not (Stdlib.Sys.file_exists (path "last"))
    in
    List.iter [ "first"; "last" ] ~f:(fun name ->
        if Stdlib.Sys.file_exists (path name) then Stdlib.Sys.remove (path name));
    gone
  in
  let toolchain_code = function
    | frame :: _ -> String.is_substring frame ~substring:"Cc_toolchain."
    | [] -> false
  in
  let result =
    Sweep.run ~within:toolchain_code ~after:files_gone (fun () ->
        Context.Cc_backend.with_temporaries acquire)
  in
  Sweep.report "cc temporaries" result;
  let site = "cc temporaries, cleaned up through a refused removal" in
  p (branch_claim site)
    (Result.is_ok result.Sweep.uninterrupted
    && files_gone ~fired_at:[]
    && Stdlib.Sys.is_directory (path "refused"));
  p (escape_claim site) (Sweep.escapes result);
  p (site ^ ": every interrupted run left neither file behind") (result.Sweep.unclean = 0);
  Unix.rmdir (path "refused");
  Unix.rmdir dir

(* --- the schedule cache's lock, descriptor and recorder cleanups (gh-ocannl-2850) --- *)

let () =
  let module SC = Ir.Schedule_cache in
  let module FI = Ir.Resource_fault_injection in
  let cache_dir = "autotune_cache_interrupt_propagation" in
  let clean_dir () =
    if Stdlib.Sys.file_exists cache_dir && Stdlib.Sys.is_directory cache_dir then (
      Array.iter (Stdlib.Sys.readdir cache_dir) ~f:(fun entry ->
          Stdlib.Sys.remove (Stdlib.Filename.concat cache_dir entry));
      Unix.rmdir cache_dir)
  in
  clean_dir ();
  Unix.mkdir cache_dir 0o700;
  Exn.protect ~finally:clean_dir ~f:(fun () ->
      let seed =
        Test_utils.Cache_plant.entry ~backend:"cc" ~source_digest:"interrupt-sc" ~best_ms:1.
          ~baseline_ms:2. ()
      in
      SC.store ~dir:cache_dir ~key:(Some "seed") seed;
      ignore (SC.lookup ~dir:cache_dir ~key:(Some "probe") : SC.entry option);
      let cleanup_frames frames =
        match frames with
        | frame :: _ ->
            String.is_substring frame ~substring:"Schedule_cache."
            || String.is_substring frame ~substring:"Stdlib__Fun."
            || String.is_substring frame ~substring:"Stdlib__Mutex."
            || String.is_substring frame ~substring:"Base__Exn."
            || String.is_substring frame ~substring:"Utils.with_acquired"
            || String.is_substring frame ~substring:"Utils.protect_cleanup"
            || String.is_substring frame ~substring:"Utils.finish_cleanup"
        | [] -> false
      in
      let lock_raises expected = function
        | Error (Failure msg) -> String.equal msg expected
        | Ok () | Error _ -> false
      in
      List.iter
        [
          ( "schedule cache read lock",
            fun () -> ignore (SC.lookup ~dir:cache_dir ~key:(Some "k") : SC.entry option) );
          ("schedule cache write lock", fun () -> SC.store ~dir:cache_dir ~key:(Some "k") seed);
        ]
        ~f:(fun (site, op) ->
          let msg = "gh2850 injected lock failure" in
          let fds_before = Test_utils.Descriptors.count () in
          let fd_leaks = ref 0 and lock_stuck = ref 0 in
          let after ~fired_at:_ =
            if (not Stdlib.Sys.win32) && Test_utils.Descriptors.count () <> fds_before then
              Int.incr fd_leaks;
            let ok =
              match SC.lookup ~dir:cache_dir ~key:(Some "probe") with
              | None | Some _ -> true
              | exception _ -> false
            in
            if not ok then Int.incr lock_stuck;
            ok && (Stdlib.Sys.win32 || Test_utils.Descriptors.count () = fds_before)
          in
          let call () =
            FI.with_callback
              (function FI.Schedule_cache_before_lock -> raise (Failure msg) | _ -> ())
              ~f:op
          in
          let points, uninterrupted = Sweep.count ~within:cleanup_frames call in
          let result = Sweep.run ~within:cleanup_frames ~points ~after call in
          Sweep.report site result;
          p (branch_claim site) (lock_raises msg uninterrupted);
          p (escape_claim site) (Sweep.escapes result);
          p (site ^ ": every interrupted run released the cache mutex") (!lock_stuck = 0);
          in_leg ~leg:posix_leg (site ^ ": every interrupted run closed the lock descriptor")
            (fun label -> p label (!fd_leaks = 0)));
      let rec_site = "schedule cache recording_cache_io" in
      let rec_msg = "gh2850 injected recording failure" in
      let in_recording frames =
        cleanup_frames frames
        || List.exists frames ~f:(fun f ->
            String.is_substring f ~substring:"Schedule_cache.recording_cache_io")
      in
      let rec_call () =
        ignore (SC.recording_cache_io (fun () -> raise (Failure rec_msg)) : unit * SC.cache_io list)
      in
      let rec_points, rec_uninterrupted = Sweep.count ~within:in_recording rec_call in
      let rec_result =
        Sweep.run ~within:in_recording ~points:rec_points
          ~after:(fun ~fired_at:_ -> SC.active_io_recorders_for_test () = 0)
          rec_call
      in
      Sweep.report rec_site rec_result;
      p (branch_claim rec_site) (lock_raises rec_msg rec_uninterrupted);
      p (escape_claim rec_site) (Sweep.escapes rec_result);
      p (rec_site ^ ": every interrupted run detached its recorder") (rec_result.Sweep.unclean = 0))
