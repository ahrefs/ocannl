(* gh-ocannl-2760: [Schedule_outcome.is_process_fatal] and [must_propagate] see through the two
   cleanup wrappers. [Base.Exn.protect] raises [Exn.Finally (e, e')] when both [~f] and [~finally]
   raise; [Stdlib.Fun.protect] raises [Fun.Finally_raised e'] when [~finally] raises. Matched only
   at the top level, an interrupt, a host OOM or an invalid setting raised by either half reaches
   every [when not (must_propagate exn)] handler as a recoverable failure, and a tuner or training
   fallback keeps going.

   Each wrapped exception is produced by the real [protect], not built by hand, so the pin follows
   the wrappers' actual raising shape. A fatal member is placed in each half of [Exn.Finally]; the
   ordinary-exception control per wrapper stays recoverable, so a predicate answering [true] for
   every wrapper fails the controls.

   [Schedule_outcome.protect] classifies through the same predicates: in a permissive compile-side
   phase, where an ordinary failure is contained as an [Unclassified] decline, a wrapped interrupt
   or invalid setting must still come back [Fatal]. The cache-replay exception, which contains an
   assertion so a stale entry is evicted, covers an unwrapped assertion only. *)

open Base
open Verdict.Claims
module Outcome = Ir.Schedule_outcome

let raised f = match f () with () -> None | exception exn -> Some exn

let exn_finally ~f ~finally =
  raised (fun () -> Exn.protect ~f:(fun () -> raise f) ~finally:(fun () -> raise finally))

let fun_finally_raised ~f ~finally =
  raised (fun () -> Stdlib.Fun.protect ~finally:(fun () -> raise finally) (fun () -> raise f))

let invalid_config =
  Utils.Invalid_config_value { key = "some_key"; value = "bogus"; expected = "an integer" }

let ordinary = Failure "ordinary failure in ~f"
let ordinary_cleanup = Failure "ordinary failure in ~finally"
let is_exn_finally = function Some (Exn.Finally _) -> true | _ -> false
let is_fun_finally_raised = function Some (Stdlib.Fun.Finally_raised _) -> true | _ -> false
let holds pred = function Some exn -> pred exn | None -> false

let () =
  let fatal_members = [ ("Sys.Break", Stdlib.Sys.Break); ("Out_of_memory", Out_of_memory) ] in
  List.iter fatal_members ~f:(fun (name, fatal) ->
      let in_finally = exn_finally ~f:ordinary ~finally:fatal in
      let in_body = exn_finally ~f:fatal ~finally:ordinary_cleanup in
      let fun_wrapped = fun_finally_raised ~f:ordinary ~finally:fatal in
      pf "Exn.protect wraps %s from ~finally in Exn.Finally" name (is_exn_finally in_finally);
      pf "Exn.Finally (ordinary, %s) is process-fatal" name
        (holds Outcome.is_process_fatal in_finally);
      pf "Exn.Finally (ordinary, %s) must propagate" name (holds Outcome.must_propagate in_finally);
      pf "Exn.protect wraps %s from ~f in Exn.Finally" name (is_exn_finally in_body);
      pf "Exn.Finally (%s, ordinary) is process-fatal" name (holds Outcome.is_process_fatal in_body);
      pf "Exn.Finally (%s, ordinary) must propagate" name (holds Outcome.must_propagate in_body);
      pf "Fun.protect wraps %s from ~finally in Fun.Finally_raised" name
        (is_fun_finally_raised fun_wrapped);
      pf "Fun.Finally_raised %s is process-fatal" name (holds Outcome.is_process_fatal fun_wrapped);
      pf "Fun.Finally_raised %s must propagate" name (holds Outcome.must_propagate fun_wrapped));
  (* An invalid setting is not process-fatal, but [must_propagate] preserves it through the wrappers
     for the same reason it preserves it unwrapped. *)
  let config_in_finally = exn_finally ~f:ordinary ~finally:invalid_config in
  let config_fun = fun_finally_raised ~f:ordinary ~finally:invalid_config in
  p "Exn.Finally (ordinary, Invalid_config_value) must propagate"
    (holds Outcome.must_propagate config_in_finally);
  p "Exn.Finally (ordinary, Invalid_config_value) is not process-fatal"
    (is_exn_finally config_in_finally && not (holds Outcome.is_process_fatal config_in_finally));
  p "Fun.Finally_raised Invalid_config_value must propagate"
    (holds Outcome.must_propagate config_fun);
  p "Fun.Finally_raised Invalid_config_value is not process-fatal"
    (is_fun_finally_raised config_fun && not (holds Outcome.is_process_fatal config_fun));
  (* Nesting: a [Fun.protect] cleanup that itself ran an [Exn.protect] double failure. *)
  let nested =
    raised (fun () ->
        Stdlib.Fun.protect
          ~finally:(fun () ->
            Exn.protect ~f:(fun () -> raise ordinary) ~finally:(fun () -> raise Stdlib.Sys.Break))
          (fun () -> ()))
  in
  p "Fun.Finally_raised (Exn.Finally (ordinary, Sys.Break)) is process-fatal"
    (holds Outcome.is_process_fatal nested);
  (* The controls: one per wrapper, every half an ordinary exception. *)
  let ordinary_exn_finally = exn_finally ~f:ordinary ~finally:ordinary_cleanup in
  let ordinary_fun = fun_finally_raised ~f:ordinary ~finally:ordinary_cleanup in
  p "control: Exn.Finally (ordinary, ordinary) is an Exn.Finally"
    (is_exn_finally ordinary_exn_finally);
  p "control: Exn.Finally (ordinary, ordinary) is recoverable"
    (not
       (holds Outcome.is_process_fatal ordinary_exn_finally
       || holds Outcome.must_propagate ordinary_exn_finally));
  p "control: Fun.Finally_raised ordinary is a Fun.Finally_raised"
    (is_fun_finally_raised ordinary_fun);
  p "control: Fun.Finally_raised ordinary is recoverable"
    (not (holds Outcome.is_process_fatal ordinary_fun || holds Outcome.must_propagate ordinary_fun))

(* Non-strict, [Candidate], [Transform], no backend classifier: the setting [classify_raw] contains
   any ordinary exception in, so only the fatal arms can answer [Fatal]. *)
let through_protect ?(strict = false) ?(provenance = Outcome.Candidate) body =
  match
    Outcome.protect ~strict ~classify_backend:(fun _ _ -> None) ~provenance ~phase:Transform body
  with
  | Ok () -> "completed"
  | Error (Outcome.Fatal _) -> "fatal"
  | Error (Outcome.Classified _) -> "contained"

let () =
  let exn_protect ~f ~finally () =
    Exn.protect ~f:(fun () -> raise f) ~finally:(fun () -> raise finally)
  in
  let fun_protect ~f ~finally () =
    Stdlib.Fun.protect ~finally:(fun () -> raise finally) (fun () -> raise f)
  in
  let is_fatal outcome = String.equal outcome "fatal" in
  p "protect: Exn.Finally (ordinary, Sys.Break) is fatal"
    (is_fatal (through_protect (exn_protect ~f:ordinary ~finally:Stdlib.Sys.Break)));
  p "protect: Exn.Finally (Out_of_memory, ordinary) is fatal"
    (is_fatal (through_protect (exn_protect ~f:Out_of_memory ~finally:ordinary_cleanup)));
  p "protect: Exn.Finally (ordinary, Invalid_config_value) is fatal"
    (is_fatal (through_protect (exn_protect ~f:ordinary ~finally:invalid_config)));
  p "protect: Fun.Finally_raised Sys.Break is fatal"
    (is_fatal (through_protect (fun_protect ~f:ordinary ~finally:Stdlib.Sys.Break)));
  p "protect control: Exn.Finally (ordinary, ordinary) is contained"
    (String.equal "contained" (through_protect (exn_protect ~f:ordinary ~finally:ordinary_cleanup)));
  p "protect control: Fun.Finally_raised ordinary is contained"
    (String.equal "contained" (through_protect (fun_protect ~f:ordinary ~finally:ordinary_cleanup)));
  (* Under both settings: the permissive one contains any other compile-side [Cache_replay] failure,
     so only the assertion arm can answer [Fatal] there. The unwrapped assertion is the control
     showing the replay exception applies at all. *)
  let assertion = Assert_failure ("cache_replay.ml", 1, 0) in
  List.iter
    [ ("strict", true); ("permissive", false) ]
    ~f:(fun (mode, strict) ->
      let replay = through_protect ~strict ~provenance:Cache_replay in
      pf "protect %s cache replay: an unwrapped assertion is contained" mode
        (String.equal "contained" (replay (fun () -> raise assertion)));
      pf "protect %s cache replay: Exn.Finally (assertion, ordinary) is fatal" mode
        (is_fatal (replay (exn_protect ~f:assertion ~finally:ordinary_cleanup)));
      pf "protect %s cache replay: Fun.Finally_raised assertion is fatal" mode
        (is_fatal (replay (fun_protect ~f:ordinary ~finally:assertion))))
