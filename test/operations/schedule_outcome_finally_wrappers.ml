(* gh-ocannl-2760: [Schedule_outcome.is_process_fatal] and [must_propagate] see through the two
   cleanup wrappers. [Base.Exn.protect] raises [Exn.Finally (e, e')] when both [~f] and [~finally]
   raise; [Stdlib.Fun.protect] raises [Fun.Finally_raised e'] when [~finally] raises. Matched only
   at the top level, an interrupt, a host OOM or an invalid setting raised by either half reaches
   every [when not (must_propagate exn)] handler as a recoverable failure, and a tuner or training
   fallback keeps going.

   Each wrapped exception is produced by the real [protect], not built by hand, so the pin follows
   the wrappers' actual raising shape. A fatal member is placed in each half of [Exn.Finally]; the
   ordinary-exception control per wrapper stays recoverable, so a predicate answering [true] for
   every wrapper fails the controls. *)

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
