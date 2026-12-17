(* gh-ocannl-2793: a Ctrl-C delivered at each sampled allocation of a call, in turn.

   A Ctrl-C reaches OCaml code as [Sys.Break] when the runtime runs its pending actions: at an
   allocation, and at the raise of an exception from C (which runs them first). [Gc.Memprof] at
   sampling rate 1 calls back at every allocation, C ones included -- a C allocation's callback runs
   at the next such point, the raise of the C call's own exception among them -- and a callback that
   raises lands its exception there. So [run f] raises [Sys.Break] at the k-th sampled allocation of
   [f], for every k until a run of [f] makes fewer than k: a Ctrl-C at each of those points in turn.
   These are the sampled allocations, not every point a signal is handled at (function entries and
   loop back-edges poll too); a handler whose scope allocates nothing, and raises nothing from C, is
   not reached by the sweep.

   [~within] narrows the count to the allocations whose call stack satisfies it (innermost frame
   first, as [Printexc.Slot.name] spells them: [Unix.open_process_out]), so one function inside a
   large call can be swept without re-running the call once per allocation of the rest.

   A sweep ends at the first run that makes no k-th allocation, so an interrupt that breaks the next
   run's state would read as the end of the call. Where a [Break] can leave such state (a device
   stream still capturing), [count] the points in a clean, uninterrupted run first and pass them as
   [~points]: exactly those are then swept, and a run that does not reach its point is counted
   [unreached]. *)

open Base

type 'a t = {
  points : int;  (** How many allocations were swept. *)
  swallowed : int;
      (** Of the runs that fired, how many ended other than by the [Break] escaping. *)
  unclean : int;  (** Of the runs that fired, how many [~after] judged left something behind. *)
  unreached : int;  (** Under [~points]: the runs that made no k-th allocation. *)
  uninterrupted : ('a, exn) Result.t;
      (** The run that made no k-th allocation; under [~points], the last run. *)
  wall_seconds : float;
}

let frame_names callstack =
  match Stdlib.Printexc.backtrace_slots callstack with
  | None -> []
  | Some slots -> Array.to_list slots |> List.filter_map ~f:Stdlib.Printexc.Slot.name

(* Whether some frame of the stack is the function [name]. *)
let in_function name frames = List.exists frames ~f:(String.equal name)

(* Starts sampling every allocation, handing [callback] whether [~within] selects it. *)
let track within callback =
  let callstack_size = if Option.is_some within then 64 else 0 in
  let selected (allocation : Stdlib.Gc.Memprof.allocation) =
    Option.value_map within ~default:true ~f:(fun within ->
        within (frame_names allocation.callstack))
  in
  let on_allocation allocation = callback ~selected allocation in
  let tracker =
    { Stdlib.Gc.Memprof.null_tracker with alloc_minor = on_allocation; alloc_major = on_allocation }
  in
  ignore (Stdlib.Gc.Memprof.start ~sampling_rate:1.0 ~callstack_size tracker : Stdlib.Gc.Memprof.t)

(* [f ()] with [armed] set exactly while it runs: the sweep's own allocations around it are not the
   call's. *)
let armed_call armed f =
  armed := true;
  let outcome =
    match f () with
    | v ->
        armed := false;
        Ok v
    | exception exn ->
        armed := false;
        Error exn
  in
  Stdlib.Gc.Memprof.stop ();
  outcome

(* How many allocations of [f] [~within] selects in one uninterrupted run, and that run's
   outcome. *)
let count ?within f =
  let seen = ref 0 and armed = ref false in
  track within (fun ~selected allocation ->
      if !armed && selected allocation then Int.incr seen;
      None);
  let outcome = armed_call armed f in
  (!seen, outcome)

type 'a point_result = { fired : bool; escaped : bool; clean : bool; outcome : ('a, exn) Result.t }

let run_point ?within ?(after = fun ~fired_at:_ -> true) ~k f =
  let seen = ref 0 and fired = ref false and armed = ref false and fired_at = ref [] in
  track within (fun ~selected allocation ->
      if !armed && selected allocation then (
        Int.incr seen;
        if !seen = k then (
          fired := true;
          if Option.is_some within then fired_at := frame_names allocation.callstack;
          raise Stdlib.Sys.Break));
      None);
  let outcome = armed_call armed f in
  let escaped = match outcome with Error Stdlib.Sys.Break -> true | _ -> false in
  let clean = if !fired then after ~fired_at:!fired_at else true in
  { fired = !fired; escaped; clean; outcome }

let run ?within ?points ?(after = fun ~fired_at:_ -> true) f =
  let t0 = Unix.gettimeofday () in
  let rec go k ~swallowed ~unclean ~unreached =
    let r = run_point ?within ~after ~k f in
    let swallowed = if r.fired && not r.escaped then swallowed + 1 else swallowed in
    let unclean = if r.fired && not r.clean then unclean + 1 else unclean in
    match points with
    | None when not r.fired ->
        {
          points = k - 1;
          swallowed;
          unclean;
          unreached;
          uninterrupted = r.outcome;
          wall_seconds = Unix.gettimeofday () -. t0;
        }
    | None -> go (k + 1) ~swallowed ~unclean ~unreached
    | Some n ->
        let unreached = if r.fired then unreached else unreached + 1 in
        if k >= n then
          {
            points = n;
            swallowed;
            unclean;
            unreached;
            uninterrupted = r.outcome;
            wall_seconds = Unix.gettimeofday () -. t0;
          }
        else go (k + 1) ~swallowed ~unclean ~unreached
  in
  match points with
  | Some n when n < 1 ->
      {
        points = 0;
        swallowed = 0;
        unclean = 0;
        unreached = 0;
        uninterrupted = Result.try_with f;
        wall_seconds = Unix.gettimeofday () -. t0;
      }
  | _ -> go 1 ~swallowed:0 ~unclean:0 ~unreached:0

(* At least one allocation was swept, every one was reached, and at every one the [Break]
   escaped. *)
let escapes { points; swallowed; unreached; _ } = points > 0 && swallowed = 0 && unreached = 0

let report site r =
  Stdio.eprintf
    "%s: %d swept allocations, %d swallowed, %d unclean, %d unreached, %.2fs wall (not part of the \
     golden)\n\
     %!"
    site r.points r.swallowed r.unclean r.unreached r.wall_seconds

(* --- Fresh-process sweep driver (gh-ocannl-2850) ---

   For sites that run once per process (process-lifetime lazies) or leave device/process state
   unusable after a [Break] (a GPU stream left in capture mode), each sweep point runs in a fresh
   child process of the same test executable. *)

type fresh_case = {
  within : (string list -> bool) option;
  after : fired_at:string list -> bool;
  uninterrupted : (unit, exn) Result.t -> bool;
  run : unit -> unit;
}

let fresh_case ?within ?(after = fun ~fired_at:_ -> true) ~uninterrupted run =
  { within; after; uninterrupted; run }

type fresh_result = {
  points : int;
  swallowed : int;
  unclean : int;
  unreached : int;
  branch_ok : bool;
  wall_seconds : float;
}

let child_tag = "interrupt-sweep-child"
let count_prefix = "SWEEP_COUNT "
let point_prefix = "SWEEP_POINT "

let find_child_args argv =
  let rec loop = function
    | tag :: case :: step :: _ when String.equal tag child_tag -> Some (case, step)
    | _ :: rest -> loop rest
    | [] -> None
  in
  loop (Array.to_list argv |> List.tl |> Option.value ~default:[])

let maybe_run_child cases =
  match find_child_args Stdlib.Sys.argv with
  | None -> ()
  | Some (case, step) -> (
      match List.Assoc.find cases ~equal:String.equal case with
      | None ->
          Stdio.eprintf "interrupt_sweep: unknown fresh-process case %S\n%!" case;
          Stdlib.exit 2
      | Some make_case -> (
          let c = make_case () in
          match step with
          | "count" ->
              let points, outcome = count ?within:c.within c.run in
              let branch_ok = c.uninterrupted outcome in
              if not branch_ok then
                Stdio.eprintf "interrupt_sweep[%s] count branch failed: %s\n%!" case
                  (match outcome with Ok () -> "Ok ()" | Error exn -> Exn.to_string exn);
              Stdio.printf "%spoints=%d branch_ok=%d\n%!" count_prefix points
                (Bool.to_int branch_ok);
              Stdlib.exit 0
          | k_str -> (
              match Int.of_string_opt k_str with
              | Some k when k >= 1 ->
                  let r = run_point ?within:c.within ~after:c.after ~k c.run in
                  if r.fired && not r.escaped then
                    Stdio.eprintf "interrupt_sweep[%s] point %d swallowed: %s\n%!" case k
                      (match r.outcome with Ok () -> "Ok ()" | Error exn -> Exn.to_string exn);
                  if r.fired && not r.clean then
                    Stdio.eprintf "interrupt_sweep[%s] point %d unclean\n%!" case k;
                  Stdio.printf "%sfired=%d escaped=%d clean=%d\n%!" point_prefix
                    (Bool.to_int r.fired) (Bool.to_int r.escaped) (Bool.to_int r.clean);
                  Stdlib.exit 0
              | _ ->
                  Stdio.eprintf "interrupt_sweep: invalid step %S\n%!" k_str;
                  Stdlib.exit 2)))

let parse_kv line =
  String.split line ~on:' ' |> List.filter_map ~f:(fun tok -> String.lsplit2 tok ~on:'=')

let find_prefixed_line prefix text =
  String.split_lines text |> List.find_map ~f:(String.chop_prefix ~prefix)

let env_with overrides =
  let same_key a b = if Stdlib.Sys.win32 then String.Caseless.equal a b else String.equal a b in
  let keep binding =
    match String.lsplit2 binding ~on:'=' with
    | Some (k, _) -> not (List.exists overrides ~f:(fun (ok, _) -> same_key k ok))
    | None -> true
  in
  let base = Array.to_list (Unix.environment ()) |> List.filter ~f:keep in
  let added = List.map overrides ~f:(fun (k, v) -> k ^ "=" ^ v) in
  Array.of_list (base @ added)

let temp_dir_env dir =
  if Stdlib.Sys.win32 then env_with [ ("TEMP", dir); ("TMP", dir) ]
  else env_with [ ("TMPDIR", dir) ]

let parse_flag = function "1" -> Some true | "0" -> Some false | _ -> None

(* Run a fresh-process child once without sweeping (e.g., to populate a cache directory or probe a
   host capability). Fails closed: returns [true] only when the child exits 0 and reports
   [branch_ok=1]. *)
let warm_fresh ?(quiet = false) ?(with_child_env = fun f -> f None) ?(extra_args = []) ~case () =
  let res =
    with_child_env (fun env -> Fresh_process.run ?env (extra_args @ [ child_tag; case; "count" ]))
  in
  let status, stdout, _ = res in
  let ok =
    match (status, find_prefixed_line count_prefix stdout) with
    | Unix.WEXITED 0, Some rest -> (
        let kv = parse_kv rest in
        match Option.bind (List.Assoc.find kv ~equal:String.equal "branch_ok") ~f:parse_flag with
        | Some true -> true
        | _ -> false)
    | _ -> false
  in
  if (not ok) && not quiet then Fresh_process.report ~label:(case ^ " (warm)") res;
  ok

let run_fresh ?(with_child_env = fun f -> f None)
    ?(with_child :
       ((string array option -> Unix.process_status * string * string) ->
       (Unix.process_status * string * string) * bool)
       option) ?(extra_args = []) ~case () =
  let t0 = Unix.gettimeofday () in
  let spawn step =
    let exec env = Fresh_process.run ?env (extra_args @ [ child_tag; case; step ]) in
    match with_child with Some run -> run exec | None -> (with_child_env exec, true)
  in
  let count_res, _ = spawn "count" in
  let status, stdout, _stderr = count_res in
  let parsed_count =
    match (status, find_prefixed_line count_prefix stdout) with
    | Unix.WEXITED 0, Some rest -> (
        let kv = parse_kv rest in
        match
          ( Option.bind (List.Assoc.find kv ~equal:String.equal "points") ~f:Int.of_string_opt,
            Option.bind (List.Assoc.find kv ~equal:String.equal "branch_ok") ~f:parse_flag )
        with
        | Some points, Some branch_ok -> Some (points, branch_ok)
        | _ -> None)
    | _ -> None
  in
  match parsed_count with
  | None ->
      Fresh_process.report ~label:(case ^ " (count)") count_res;
      {
        points = 0;
        swallowed = 0;
        unclean = 0;
        unreached = 1;
        branch_ok = false;
        wall_seconds = Unix.gettimeofday () -. t0;
      }
  | Some (points, branch_ok) ->
      if (not branch_ok) || points = 0 then
        Fresh_process.report ~label:(case ^ " (count)") count_res;
      let swallowed = ref 0 and unclean = ref 0 and unreached = ref 0 in
      for k = 1 to points do
        let step_res, post_clean = spawn (Int.to_string k) in
        let status, stdout, _stderr = step_res in
        match (status, find_prefixed_line point_prefix stdout) with
        | Unix.WEXITED 0, Some rest -> (
            let kv = parse_kv rest in
            match
              ( Option.bind (List.Assoc.find kv ~equal:String.equal "fired") ~f:parse_flag,
                Option.bind (List.Assoc.find kv ~equal:String.equal "escaped") ~f:parse_flag,
                Option.bind (List.Assoc.find kv ~equal:String.equal "clean") ~f:parse_flag )
            with
            | Some fired, Some escaped, Some clean ->
                if not fired then Int.incr unreached
                else (
                  if not escaped then (
                    Int.incr swallowed;
                    Fresh_process.report ~label:(Printf.sprintf "%s (point %d)" case k) step_res);
                  if not (clean && post_clean) then (
                    Int.incr unclean;
                    Fresh_process.report ~label:(Printf.sprintf "%s (unclean %d)" case k) step_res))
            | _ ->
                Int.incr swallowed;
                Fresh_process.report ~label:(Printf.sprintf "%s (malformed %d)" case k) step_res)
        | _ ->
            Int.incr swallowed;
            Fresh_process.report ~label:(Printf.sprintf "%s (crashed %d)" case k) step_res
      done;
      {
        points;
        swallowed = !swallowed;
        unclean = !unclean;
        unreached = !unreached;
        branch_ok;
        wall_seconds = Unix.gettimeofday () -. t0;
      }

let fresh_escapes { points; swallowed; unreached; _ } = points > 0 && swallowed = 0 && unreached = 0

let report_fresh site r =
  Stdio.eprintf
    "%s: %d swept allocations, %d swallowed, %d unclean, %d unreached, %.2fs wall (not part of the \
     golden)\n\
     %!"
    site r.points r.swallowed r.unclean r.unreached r.wall_seconds
