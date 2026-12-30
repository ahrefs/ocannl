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

(* gh-ocannl-2821, the transports: [Outcome.tag] re-raises a phase's failure as [Raised_at (phase,
   exn, bt)], which [Outcome.protect] unwraps only at the top level. A tagged body under an
   [Exn.protect] whose cleanup also raises reaches [protect] as [Exn.Finally (Raised_at _, _)], and
   a fatal payload inside it must still be fatal. No library cleanup wrapping a tagged body raises
   today (each restores a reference or adds a span), so these build the shape with the real [tag]
   and the real wrappers. The ordinary payload in each wrapper is the control: still recoverable,
   still contained. *)
let tagged phase exn () = Outcome.tag phase (fun () -> raise exn)

let () =
  let tag_in_body =
    raised (fun () ->
        Exn.protect ~f:(tagged Outcome.Launch Stdlib.Sys.Break) ~finally:(fun () ->
            raise ordinary_cleanup))
  in
  p "Exn.protect over a tagged Sys.Break raises Exn.Finally (Raised_at (Launch, Sys.Break), _)"
    (match tag_in_body with
    | Some (Exn.Finally (Outcome.Raised_at (Outcome.Launch, Stdlib.Sys.Break, _), _)) -> true
    | _ -> false);
  p "Exn.Finally (Raised_at Sys.Break, ordinary) is process-fatal"
    (holds Outcome.is_process_fatal tag_in_body);
  p "Exn.Finally (Raised_at Sys.Break, ordinary) must propagate"
    (holds Outcome.must_propagate tag_in_body);
  let tag_in_cleanup =
    raised (fun () ->
        Stdlib.Fun.protect ~finally:(tagged Outcome.Sync Out_of_memory) (fun () -> ()))
  in
  p "Fun.protect over a tagged cleanup raises Fun.Finally_raised (Raised_at (Sync, Out_of_memory))"
    (match tag_in_cleanup with
    | Some (Stdlib.Fun.Finally_raised (Outcome.Raised_at (Outcome.Sync, Out_of_memory, _))) -> true
    | _ -> false);
  p "Fun.Finally_raised (Raised_at Out_of_memory) is process-fatal"
    (holds Outcome.is_process_fatal tag_in_cleanup);
  let config_tagged =
    raised (fun () ->
        Exn.protect ~f:(fun () -> raise ordinary) ~finally:(tagged Outcome.Transform invalid_config))
  in
  p "Exn.Finally (ordinary, Raised_at Invalid_config_value) must propagate"
    (holds Outcome.must_propagate config_tagged);
  p "Exn.Finally (ordinary, Raised_at Invalid_config_value) is not process-fatal"
    (is_exn_finally config_tagged && not (holds Outcome.is_process_fatal config_tagged));
  (* A transport with no wrapper around it: the same predicates, for a handler between [tag] and the
     [protect] that would unwrap it. *)
  let bare_transport = raised (tagged Outcome.Preflight Stdlib.Sys.Break) in
  p "a bare Raised_at Sys.Break is process-fatal" (holds Outcome.is_process_fatal bare_transport);
  let ordinary_tagged =
    raised (fun () ->
        Exn.protect ~f:(tagged Outcome.Launch ordinary) ~finally:(fun () -> raise ordinary_cleanup))
  in
  p "control: Exn.Finally (Raised_at ordinary, ordinary) is an Exn.Finally"
    (is_exn_finally ordinary_tagged);
  p "control: Exn.Finally (Raised_at ordinary, ordinary) is recoverable"
    (not
       (holds Outcome.is_process_fatal ordinary_tagged
       || holds Outcome.must_propagate ordinary_tagged));
  let is_fatal outcome = String.equal outcome "fatal" in
  p "protect: Exn.Finally (Raised_at Sys.Break, ordinary) is fatal"
    (is_fatal
       (through_protect (fun () ->
            Exn.protect ~f:(tagged Outcome.Launch Stdlib.Sys.Break) ~finally:(fun () ->
                raise ordinary_cleanup))));
  (* The record names the phase the payload was tagged at, not the boundary's [Transform]: it is
     what a [Search_died] report says the search died in. *)
  p "protect at Transform: Exn.Finally (Raised_at (Launch, Sys.Break), ordinary) records Launch"
    (match
       Outcome.protect ~strict:false
         ~classify_backend:(fun _ _ -> None)
         ~provenance:Outcome.Candidate ~phase:Transform
         (fun () ->
           Exn.protect ~f:(tagged Outcome.Launch Stdlib.Sys.Break) ~finally:(fun () ->
               raise ordinary_cleanup))
     with
    | Error (Outcome.Fatal { phase = Launch; cause = None; exn = Exn.Finally _; _ }) -> true
    | _ -> false);
  p "protect: Fun.Finally_raised (Raised_at Invalid_config_value) is fatal"
    (is_fatal
       (through_protect (fun () ->
            Stdlib.Fun.protect ~finally:(tagged Outcome.Sync invalid_config) (fun () -> ()))));
  p "protect control: Exn.Finally (Raised_at ordinary, ordinary) is contained"
    (String.equal "contained"
       (through_protect (fun () ->
            Exn.protect ~f:(tagged Outcome.Transform ordinary) ~finally:(fun () ->
                raise ordinary_cleanup))))

(* gh-ocannl-2821, [Cause_at]: it carries a cause rather than an exception, so the fatal predicates
   have nothing to look into; but an uncontainable cause is fatal at [protect], and it stays fatal
   with a cleanup failure beside it. Permissive [Backend_link], where an ordinary wrapper is
   contained, so only the uncontainable arm can answer [Fatal]; the containable cause is the
   control. *)
let () =
  let link_rejected stage =
    Outcome.Backend_rejected
      { backend = "test"; stage; severity = Outcome.Environment; detail = "refused" }
  in
  let uncontainable_cause = link_rejected Outcome.dlopen_stage in
  let containable_cause = link_rejected "test_stage" in
  let at_link body =
    match
      Outcome.protect ~strict:false
        ~classify_backend:(fun _ _ -> None)
        ~provenance:Outcome.Candidate ~phase:Backend_link body
    with
    | Ok () -> "completed"
    | Error (Outcome.Fatal _) -> "fatal"
    | Error (Outcome.Classified _) -> "contained"
  in
  let wrapped cause () =
    Exn.protect
      ~f:(fun () -> raise (Outcome.link_decline cause))
      ~finally:(fun () -> raise ordinary_cleanup)
  in
  p "control: the dlopen rejection is uncontainable at Backend_link"
    (Outcome.uncontainable Backend_link uncontainable_cause
    && not (Outcome.uncontainable Backend_link containable_cause));
  p "protect: a bare uncontainable Cause_at is fatal"
    (String.equal "fatal" (at_link (fun () -> raise (Outcome.link_decline uncontainable_cause))));
  p "protect: Exn.Finally (uncontainable Cause_at, ordinary) is fatal"
    (String.equal "fatal" (at_link (wrapped uncontainable_cause)));
  (* Under a [protect] of another phase, the fatal record names the rejection's own phase and cause,
     as a bare one's does, and keeps the wrapper so the cleanup failure is not lost. *)
  p "protect at Transform: the wrapped uncontainable Cause_at's record keeps its phase and cause"
    (match
       Outcome.protect ~strict:false
         ~classify_backend:(fun _ _ -> None)
         ~provenance:Outcome.Candidate ~phase:Transform (wrapped uncontainable_cause)
     with
    | Error (Outcome.Fatal { phase = Backend_link; cause = Some cause; exn = Exn.Finally _; _ }) ->
        Outcome.equal_cause cause uncontainable_cause
    | _ -> false);
  (* Both fatal at once: a tagged [Backend_compile] body whose link-side rejection meets a cleanup
     raising [Out_of_memory] (a census's recording cleanup around a cc load). The record keeps the
     uncontainable cause and its phase, not the tag's phase with no cause. *)
  p
    "protect: Raised_at (Backend_compile, Exn.Finally (uncontainable Cause_at, Out_of_memory)) \
     records the cause"
    (match
       Outcome.protect ~strict:false
         ~classify_backend:(fun _ _ -> None)
         ~provenance:Outcome.Candidate ~phase:Transform
         (fun () ->
           Outcome.tag Outcome.Backend_compile (fun () ->
               Exn.protect
                 ~f:(fun () -> raise (Outcome.link_decline uncontainable_cause))
                 ~finally:(fun () -> raise Out_of_memory)))
     with
    | Error (Outcome.Fatal { phase = Backend_link; cause = Some cause; exn = Exn.Finally _; _ }) ->
        Outcome.equal_cause cause uncontainable_cause
    | _ -> false);
  p "protect control: Exn.Finally (containable Cause_at, ordinary) is contained"
    (String.equal "contained" (at_link (wrapped containable_cause)))

(* gh-ocannl-2821, the typed declines: [Device_memory_exhausted] and [Wait_bound_expired] are
   classified by their own arms, before the backend's classifier, only when they arrive bare.
   [Exn.Finally] is two failures, and the typed cause explains one of them; [Fun.Finally_raised]
   exposes only the cleanup's exception, so whether the body also failed is unknown. A wrapped typed
   decline takes the generic path, as a wrapped cache-replay assertion does above. Where an ordinary
   failure would be fatal -- at [Launch], with no backend classifier, and in a strict compile-side
   phase -- so is the wrapper; the bare exception is the control showing the typed arm applies. *)
let () =
  let exhausted =
    Outcome.Device_memory_exhausted
      { backend = "test"; requested = 1024; free = Some 512; detail = "refused" }
  in
  let expired =
    Outcome.Wait_bound_expired { backend = "test"; bound_s = 1.0; depth = 1; reference_ms = None }
  in
  let classify ~strict ~phase body =
    match
      Outcome.protect ~strict
        ~classify_backend:(fun _ _ -> None)
        ~provenance:Outcome.Candidate ~phase body
    with
    | Ok () -> "completed"
    | Error (Outcome.Fatal _) -> "fatal"
    | Error
        (Outcome.Classified
           { cause = Outcome.Resource_exceeded { resource = Outcome.Device_memory; _ }; _ }) ->
        "device memory decline"
    | Error (Outcome.Classified { cause = Outcome.Backend_rejected { stage; _ }; _ })
      when String.equal stage Outcome.wait_bound_stage ->
        "wait bound decline"
    | Error (Outcome.Classified _) -> "other decline"
  in
  List.iter
    [
      ("Device_memory_exhausted", exhausted, "device memory decline");
      ("Wait_bound_expired", expired, "wait bound decline");
    ]
    ~f:(fun (name, typed, decline) ->
      List.iter
        [ ("Launch", false, Outcome.Launch); ("strict Transform", true, Outcome.Transform) ]
        ~f:(fun (setting, strict, phase) ->
          let classify = classify ~strict ~phase in
          pf "%s: a bare %s is its typed decline" setting name
            (String.equal decline (classify (fun () -> raise typed)));
          pf "%s: Exn.Finally (%s, ordinary) is fatal" setting name
            (String.equal "fatal"
               (classify (fun () ->
                    Exn.protect
                      ~f:(fun () -> raise typed)
                      ~finally:(fun () -> raise ordinary_cleanup))));
          pf "%s: Exn.Finally (ordinary, %s) is fatal" setting name
            (String.equal "fatal"
               (classify (fun () ->
                    Exn.protect ~f:(fun () -> raise ordinary) ~finally:(fun () -> raise typed))));
          pf "%s: Fun.Finally_raised %s is fatal" setting name
            (String.equal "fatal"
               (classify (fun () ->
                    Stdlib.Fun.protect ~finally:(fun () -> raise typed) (fun () -> ()))))))
