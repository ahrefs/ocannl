(* What the two real-stall Metal tests read off the OS rather than off the backend under test
   (gh-ocannl-2082, gh-ocannl-2139): whether macOS killed a hung kernel, a bound on a run that no
   OCaml code in the process can enforce, and the opt-in guard that keeps an unattended run from
   ever dispatching a stalling kernel (gh-ocannl-2895). Shared by metal_gpu_hang_failure and
   metal_wait_bound_real_hang, which each choose a leg on [recovery_count] and gate dispatch through
   [with_stall_opt_in], and by the hand-run probe test/metal_probe/metal_hang_probe.ml, so the probe
   and the tests cannot disagree on what a recovery is. *)

open Base

(* Hand-run opt-in guard for real Metal GPU stalls (gh-ocannl-2895): a stalling kernel can outlast
   macOS's 40 s WindowServer watchdog and end the user's login session, so the two stall executables
   open no device and dispatch no stall unless this tool variable holds its one exact value. Fails
   closed on unset, empty or any other value. No file in the repository sets it; the two hand-run
   rules declare `(env_var OCANNL_TOOL_TEST_ALLOW_METAL_STALL)` so setting it reruns them. *)
let stall_opt_in_env_var = "OCANNL_TOOL_TEST_ALLOW_METAL_STALL"
let stall_opt_in_value = "1"

let stall_opt_in_holds = function
  | Some value -> String.equal value stall_opt_in_value
  | None -> false

(* Literal name directly in [Stdlib.Sys.getenv_opt] so [env_var_deps] tracks the by-name read. *)
let read_stall_opt_in () = Stdlib.Sys.getenv_opt "OCANNL_TOOL_TEST_ALLOW_METAL_STALL"

let stall_opt_in_enabled ?getenv () =
  let raw =
    match getenv with None -> read_stall_opt_in () | Some lookup -> lookup stall_opt_in_env_var
  in
  stall_opt_in_holds raw

let with_stall_opt_in ?getenv dispatch =
  if stall_opt_in_enabled ?getenv () then Some (dispatch ()) else None

let stall_hand_run_command ~alias =
  Printf.sprintf "env OCANNL_BACKEND=metal %s=%s dune build @%s" stall_opt_in_env_var
    stall_opt_in_value alias

let stall_skip_reason ~alias =
  Printf.sprintf
    "real GPU stall opt-in absent (%s=%s required; run `%s` by hand with the Mac's user present \
     and agreeing)"
    stall_opt_in_env_var stall_opt_in_value (stall_hand_run_command ~alias)

(* The GPU recoveries the IORegistry has counted since boot, summed over its accelerators. A kill of
   a hung kernel is one. Fails rather than reading 0 when [ioreg] fails, names no counter or prints
   one that does not parse: a leg chosen on a 0 that was never read would claim the OS did not
   kill. *)
let recovery_count () =
  let ic = Unix.open_process_in "/usr/sbin/ioreg -r -c IOAccelerator -l" in
  let samples = ref 0 in
  let rec sum acc =
    match Stdio.In_channel.input_line ic with
    | None -> acc
    | Some line -> (
        match String.substr_index line ~pattern:"\"recoveryCount\"=" with
        | None -> sum acc
        | Some i -> (
            let rest = String.drop_prefix line (i + 16) in
            let len =
              Option.value ~default:(String.length rest)
                (String.lfindi rest ~f:(fun _ c -> not (Char.is_digit c)))
            in
            match Int.of_string_opt (String.prefix rest len) with
            | Some v ->
                Int.incr samples;
                sum (acc + v)
            | None -> failwith ("unparseable recoveryCount in: " ^ line)))
  in
  let count = sum 0 in
  match Unix.close_process_in ic with
  | Unix.WEXITED 0 when !samples > 0 -> count
  | _ -> failwith "ioreg gave no GPU recoveryCount: whether the OS killed the kernel is unknown"

(* A hard bound on the whole run that needs no OCaml code to run: a wait stuck in a native call
   defers a SIGALRM handler for as long as it lasts. A separate process sends the default-action
   SIGTERM, which ends this one and fails the run; [at_exit] retires it on a normal end. A process
   ended by a signal runs no [at_exit], so the watchdog signals only while it is still this
   process's child: a second one armed for later must not hit a process that has since reused the
   pid. *)
let arm_watchdog ~seconds =
  let null = Unix.openfile "/dev/null" [ O_RDWR ] 0 in
  let watchdog =
    Unix.create_process "/bin/sh"
      [|
        "sh";
        "-c";
        Printf.sprintf "sleep %d; [ \"$(ps -o ppid= -p $$ | tr -d ' ')\" = %d ] && kill -TERM %d"
          seconds (Unix.getpid ()) (Unix.getpid ());
      |]
      null null null
  in
  Unix.close null;
  Stdlib.at_exit (fun () -> try Unix.kill watchdog Stdlib.Sys.sigkill with _ -> ())
