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

   [~functions] selects allocations with any listed frame on the stack ([Exact] for whole frame
   names, [Substrings] for fragments including binding closures). Each listed name must occur,
   including names sharing a stack. [~within] is the alternative for custom predicates with their
   own coverage checks. Named fresh sweeps pass the list after the child step in argv. The parent
   reads exactly one SWEEP_COUNT line (points, branch_ok, one seen bit per name in order) or
   SWEEP_POINT line (fired, escaped, clean). Other stdout is unrelated.

   [~within] narrows the count to the allocations whose call stack satisfies it (innermost frame
   first, as [Printexc.Slot.name] spells them: [Unix.open_process_out]), so one function inside a
   large call can be swept without re-running the call once per allocation of the rest.

   An allocation made while the runtime runs a finaliser is never a point (gh-ocannl-3297), whatever
   [~within] or [~functions] says of its stack. A collection runs finalisers on top of whatever code
   it interrupts, so their frames sit on the swept call's, but what becomes of an interrupt there is
   the finaliser's doing: the GPU bindings' finalisers drop every exception on purpose. Which
   finalisers run, and where, depends on what earlier code left to collect. So the sweep says
   nothing of a Ctrl-C delivered inside a finaliser. The exception is a sweep itself started inside
   one: finalisers do not nest, so every allocation there is the call's own.

   A sweep ends at the first run that makes no k-th allocation, so an interrupt that breaks the next
   run's state would read as the end of the call. Where a [Break] can leave such state (a device
   stream still capturing), [count] the points in a clean, uninterrupted run first and pass them as
   [~points]: exactly those are then swept, and a run that does not reach its point is counted
   [unreached]. *)

open Base

type 'a t = {
  missing : string list;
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

type functions = Exact of string list | Substrings of string list

let requested = function
  | None -> []
  | Some (Exact [] | Substrings []) -> invalid_arg "Interrupt_sweep: empty function list"
  | Some (Exact names | Substrings names) -> names

let selection ~counting within spec =
  let matches =
    match spec with
    | None | Some (Exact _) -> in_function
    | Some (Substrings _) ->
        fun substring frames -> List.exists frames ~f:(String.is_substring ~substring)
  in
  let functions = requested spec in
  let missing = ref functions in
  let record frames = missing := List.filter !missing ~f:(fun name -> not (matches name frames)) in
  let within =
    match (within, functions) with
    | _, [] -> within
    | Some _, _ -> invalid_arg "Interrupt_sweep: choose either within or functions"
    | None, _ ->
        Some
          (fun frames ->
            let selected = List.exists functions ~f:(fun name -> matches name frames) in
            if counting && selected then record frames;
            selected)
  in
  (within, record, missing)

external running_finaliser : unit -> bool = "ocannl_test_running_finaliser" [@@noalloc]

(* Starts sampling every allocation, handing [callback] whether it is the call's own and [~within]
   selects it. The flag is read when the callback runs, which is where its exception lands. *)
let track within callback =
  let callstack_size = if Option.is_some within then 64 else 0 in
  let started_in_finaliser = running_finaliser () in
  let selected (allocation : Stdlib.Gc.Memprof.allocation) =
    (started_in_finaliser || not (running_finaliser ()))
    && Option.value_map within ~default:true ~f:(fun within ->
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

type 'a point_result = {
  fired : bool;
  escaped : bool;
  clean : bool;
  fired_at : string list;  (** Under [~within], the stack the interrupt fired at. *)
  outcome : ('a, exn) Result.t;
}

(* Which handler dropped the interrupt is readable only off the stack it fired at. *)
let report_swallowed ~case ~k r =
  if r.fired && not r.escaped then
    Stdio.eprintf "interrupt_sweep%s point %d swallowed: %s, %s\n%!" case k
      (match r.outcome with Ok _ -> "Ok" | Error exn -> Exn.to_string exn)
      (match r.fired_at with
      | [] -> "no stack taken without ~within or ~functions"
      | frames -> "fired at: " ^ String.concat ~sep:" < " frames)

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
  { fired = !fired; escaped; clean; fired_at = !fired_at; outcome }

let run ?within ?functions ?points ?(after = fun ~fired_at:_ -> true) f =
  let t0 = Unix.gettimeofday () in
  let within, record, missing = selection ~counting:false within functions in
  (* A cleanup after a Break may allocate under a required name without ever being interrupted
     there. Credit only the stack where the interrupt fired. *)
  let after ~fired_at =
    record fired_at;
    after ~fired_at
  in
  let rec go k ~swallowed ~unclean ~unreached =
    let r = run_point ?within ~after ~k f in
    report_swallowed ~case:"" ~k r;
    let swallowed = if r.fired && not r.escaped then swallowed + 1 else swallowed in
    let unclean = if r.fired && not r.clean then unclean + 1 else unclean in
    match points with
    | None when not r.fired ->
        {
          missing = !missing;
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
            missing = !missing;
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
        missing = !missing;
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
let escapes { points; swallowed; unreached; missing; _ } =
  points > 0 && swallowed = 0 && unreached = 0 && List.is_empty missing

let report_missing site missing =
  List.iter missing ~f:(fun name -> Stdio.eprintf "%s: no sampled allocation in %s\n%!" site name)

let report site r =
  report_missing site r.missing;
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
  missing : string list;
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
    | tag :: case :: step :: functions when String.equal tag child_tag ->
        let spec =
          match functions with
          | [] -> None
          | "exact" :: names -> Some (Exact names)
          | "substrings" :: names -> Some (Substrings names)
          | _ -> invalid_arg "Interrupt_sweep: invalid child selector"
        in
        Some (case, step, spec)
    | _ :: rest -> loop rest
    | [] -> None
  in
  loop (Array.to_list argv |> List.tl |> Option.value ~default:[])

let maybe_run_child cases =
  match find_child_args Stdlib.Sys.argv with
  | None -> ()
  | Some (case, step, functions) -> (
      match List.Assoc.find cases ~equal:String.equal case with
      | None ->
          Stdio.eprintf "interrupt_sweep: unknown fresh-process case %S\n%!" case;
          Stdlib.exit 2
      | Some make_case -> (
          let c = make_case () in
          let within, _, missing =
            selection ~counting:(String.equal step "count") c.within functions
          in
          match step with
          | "count" ->
              let points, outcome = count ?within c.run in
              let branch_ok = c.uninterrupted outcome in
              if not branch_ok then
                Stdio.eprintf "interrupt_sweep[%s] count branch failed: %s\n%!" case
                  (match outcome with Ok () -> "Ok ()" | Error exn -> Exn.to_string exn);
              let seen =
                String.of_char_list
                  (List.map (requested functions) ~f:(fun name ->
                       if List.mem !missing name ~equal:String.equal then '0' else '1'))
              in
              Stdio.printf "%spoints=%d branch_ok=%d seen=%s\n%!" count_prefix points
                (Bool.to_int branch_ok) seen;
              Stdlib.exit 0
          | k_str -> (
              match Int.of_string_opt k_str with
              | Some k when k >= 1 ->
                  let r = run_point ?within ~after:c.after ~k c.run in
                  report_swallowed ~case:(Printf.sprintf "[%s]" case) ~k r;
                  if r.fired && not r.clean then
                    Stdio.eprintf "interrupt_sweep[%s] point %d unclean\n%!" case k;
                  Stdio.printf "%sfired=%d escaped=%d clean=%d\n%!" point_prefix
                    (Bool.to_int r.fired) (Bool.to_int r.escaped) (Bool.to_int r.clean);
                  Stdlib.exit 0
              | _ ->
                  Stdio.eprintf "interrupt_sweep: invalid step %S\n%!" k_str;
                  Stdlib.exit 2)))

let fields prefix stdout =
  match String.split_lines stdout |> List.filter_map ~f:(String.chop_prefix ~prefix) with
  | [ line ] -> String.split line ~on:' ' |> List.map ~f:(String.lsplit2 ~on:'=')
  | _ -> []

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

let parse_count functions = function
  | Unix.WEXITED 0, stdout, _ -> (
      match fields count_prefix stdout with
      | [ Some ("points", n); Some ("branch_ok", flag); Some ("seen", seen) ]
        when String.length seen = List.length functions
             && String.for_all seen ~f:(function '0' | '1' -> true | _ -> false) -> (
          match (Int.of_string_opt n, parse_flag flag) with
          | Some points, Some branch_ok when points >= 0 && String.equal n (Int.to_string points) ->
              let missing = List.filteri functions ~f:(fun i _ -> Char.equal seen.[i] '0') in
              Some (points, branch_ok, missing)
          | _ -> None)
      | _ -> None)
  | _ -> None

(* Run a fresh-process child once without sweeping (e.g., to populate a cache directory or probe a
   host capability). Fails closed: returns [true] only when the child exits 0 and reports
   [branch_ok=1]. *)
let warm_fresh ?(quiet = false) ?(with_child_env = fun f -> f None) ?(extra_args = []) ~case () =
  let res =
    with_child_env (fun env -> Fresh_process.run ?env (extra_args @ [ child_tag; case; "count" ]))
  in
  let ok = match parse_count [] res with Some (_, true, _) -> true | _ -> false in
  if (not ok) && not quiet then Fresh_process.report ~label:(case ^ " (warm)") res;
  ok

let run_fresh ?functions ?(with_child_env = fun f -> f None)
    ?(with_child :
       ((string array option -> Unix.process_status * string * string) ->
       (Unix.process_status * string * string) * bool)
       option) ?(extra_args = []) ~case () =
  let t0 = Unix.gettimeofday () in
  let args =
    match functions with
    | None -> []
    | Some (Exact names) -> "exact" :: names
    | Some (Substrings names) -> "substrings" :: names
  in
  let functions = requested functions in
  let spawn step =
    let exec env = Fresh_process.run ?env (extra_args @ (child_tag :: case :: step :: args)) in
    match with_child with Some run -> run exec | None -> (with_child_env exec, true)
  in
  let count_res, _ = spawn "count" in
  match parse_count functions count_res with
  | None ->
      Fresh_process.report ~label:(case ^ " (count)") count_res;
      {
        missing = functions;
        points = 0;
        swallowed = 0;
        unclean = 0;
        unreached = 1;
        branch_ok = false;
        wall_seconds = Unix.gettimeofday () -. t0;
      }
  | Some (points, branch_ok, missing) ->
      if (not branch_ok) || points = 0 then
        Fresh_process.report ~label:(case ^ " (count)") count_res;
      let swallowed = ref 0 and unclean = ref 0 and unreached = ref 0 in
      for k = 1 to points do
        let step_res, post_clean = spawn (Int.to_string k) in
        let status, stdout, _stderr = step_res in
        match (status, fields point_prefix stdout) with
        | ( Unix.WEXITED 0,
            [ Some ("fired", fired); Some ("escaped", escaped); Some ("clean", clean) ] ) -> (
            match (parse_flag fired, parse_flag escaped, parse_flag clean) with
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
        missing;
        points;
        swallowed = !swallowed;
        unclean = !unclean;
        unreached = !unreached;
        branch_ok;
        wall_seconds = Unix.gettimeofday () -. t0;
      }

let fresh_escapes { points; swallowed; unreached; missing; _ } =
  points > 0 && swallowed = 0 && unreached = 0 && List.is_empty missing

let report_fresh site r =
  report_missing site r.missing;
  Stdio.eprintf
    "%s: %d swept allocations, %d swallowed, %d unclean, %d unreached, %.2fs wall (not part of the \
     golden)\n\
     %!"
    site r.points r.swallowed r.unclean r.unreached r.wall_seconds
