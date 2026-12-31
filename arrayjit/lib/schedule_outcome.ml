open Base

type phase =
  | Lowering
  | Transform
  | Hardware_limits
  | Backend_codegen
  | Backend_compile
  | Backend_link
  | Preflight
  | Launch
  | Sync
[@@deriving sexp_of, compare, equal]

type resource =
  | Workgroup_threads
  | Workgroup_memory
  | Thread_scratch
  | Workgroup_x_extent
  | Workgroup_y_extent
  | Workgroup_z_extent
  | Grid_x_extent
  | Grid_y_extent
  | Grid_z_extent
  | Device_memory
[@@deriving sexp_of, compare, equal]

type severity = Expected | Compiler_bug | Configuration | Environment
[@@deriving sexp_of, compare, equal]

type execution_effect = No_device_writes | Writes_may_have_occurred
[@@deriving sexp_of, compare, equal]

type cause =
  | Illegal_schedule of { check : string; detail : string }
  | Unsupported of { feature : string; detail : string }
  | Resource_exceeded of {
      resource : resource;
      requested : int;
      limit : int option;
      detail : string;
    }
  | Backend_rejected of { backend : string; stage : string; severity : severity; detail : string }
  | Unclassified of { phase : phase; exn_constructor : string; detail : string }
  | Seed_evicted of { family : string; detail : string }
  | Not_dispatched of { origin : string; detail : string }
[@@deriving sexp_of, equal]

type rejection_key =
  | Illegal_schedule_key of string
  | Unsupported_key of string
  | Resource_exceeded_key of resource
  | Backend_rejected_key of string * string * severity
  | Unclassified_key of phase * string
  | Seed_evicted_key of string
  | Not_dispatched_key of string
[@@deriving sexp_of, compare, equal]

let key_of_cause = function
  | Illegal_schedule { check; _ } -> Illegal_schedule_key check
  | Unsupported { feature; _ } -> Unsupported_key feature
  | Resource_exceeded { resource; _ } -> Resource_exceeded_key resource
  | Backend_rejected { backend; stage; severity; _ } ->
      Backend_rejected_key (backend, stage, severity)
  | Unclassified { phase; exn_constructor; _ } -> Unclassified_key (phase, exn_constructor)
  | Seed_evicted { family; _ } -> Seed_evicted_key family
  | Not_dispatched { origin; _ } -> Not_dispatched_key origin

let compiler_stage = "compiler"
let dlopen_stage = "dlopen"
let artifact_missing_stage = "artifact_missing"
let codesign_stage = "codesign"
let toolchain_stage = "toolchain"

let uncontainable phase cause =
  match (phase, cause) with
  | Backend_link, Backend_rejected { stage; _ } ->
      List.mem [ dlopen_stage; artifact_missing_stage; codesign_stage ] stage ~equal:String.equal
  | Backend_compile, Backend_rejected { stage; _ } -> String.equal stage toolchain_stage
  | _ -> false

type fatal = {
  exn : exn;
  backtrace : Stdlib.Printexc.raw_backtrace;
  phase : phase;
  candidate : string option;
  cause : cause option;
}

type classified_cause = { phase : phase; cause : cause; execution_effect : execution_effect }
[@@deriving sexp_of, equal]

type failure = Classified of classified_cause | Fatal of fatal
type 'a outcome = ('a, failure) Result.t

exception Cause_at of phase * cause

let transform_decline cause = Cause_at (Transform, cause)
let limits_decline cause = Cause_at (Hardware_limits, cause)
let compile_decline cause = Cause_at (Backend_compile, cause)
let link_decline cause = Cause_at (Backend_link, cause)
let codegen_decline cause = Cause_at (Backend_codegen, cause)

exception Raised_at of phase * exn * Stdlib.Printexc.raw_backtrace
exception Link_floor_violation of string

exception
  Device_memory_exhausted of {
    backend : string;
    requested : int;
    free : int option;
    detail : string;
  }

let () =
  Stdlib.Printexc.register_printer (function
    | Device_memory_exhausted { backend; requested; free; detail } ->
        Some
          (Printf.sprintf
             "%s: device memory exhausted: an allocation of %d bytes was refused%s (%s)" backend
             requested
             (Option.value_map free ~default:"" ~f:(Printf.sprintf ", %d bytes free"))
             detail)
    | _ -> None)

let wait_bound_stage = "wait_bound"

exception
  Wait_bound_expired of {
    backend : string;
    bound_s : float;
    depth : int;
    reference_ms : float option;
  }

let () =
  Stdlib.Printexc.register_printer (function
    | Wait_bound_expired { backend; bound_s; depth; reference_ms } ->
        Some
          (Printf.sprintf
             "%s: a timing wait closing %d launch(es) did not complete within its host-side bound \
              of %gs (%s); the device's work is still outstanding and may still be writing, so the \
              device is abandoned for the rest of the process (no recovery: gh-ocannl-2133)"
             backend depth bound_s
             (match reference_ms with
             | None -> "the floor; no completed reading to scale"
             | Some ms -> Printf.sprintf "scaled from a %gms per-launch reading" ms))
    | _ -> None)

type provenance = Candidate | Cache_replay | Advisory | User_schedule
[@@deriving sexp_of, compare, equal]

let strict_failure_classification =
  lazy (Utils.registered_flag ~arg_name:"strict_failure_classification")

(* gh-ocannl-2760: [Exn.protect] raises [Exn.Finally (e, e')] when both [~f] and [~finally] raise,
   and [Fun.protect] raises [Fun.Finally_raised e'] when [~finally] does, so a failure that must
   propagate can arrive as either half of a wrapper; matched only at the top level, it would be
   contained as recoverable. The [is_*] predicates below see through both, and [classify_raw]'s
   fatal arm is [must_propagate]. gh-ocannl-2821: a tagged body's failure travels as [Raised_at],
   which [protect] unwraps only at the top level, so inside a wrapper it would hide its payload: the
   predicates see through it too. *)
(* [find] is handed the phase of the nearest [Raised_at] enclosing the exception it is shown, if
   any: where a wrapped failure was raised, for the fatal record (gh-ocannl-2821). *)
let rec find_through_wrappers ?raised_phase find exn =
  match find raised_phase exn with
  | Some _ as found -> found
  | None -> (
      match exn with
      | Exn.Finally (e, e') ->
          Option.first_some
            (find_through_wrappers ?raised_phase find e)
            (find_through_wrappers ?raised_phase find e')
      | Stdlib.Fun.Finally_raised e -> find_through_wrappers ?raised_phase find e
      | Raised_at (phase, e, _) -> find_through_wrappers ~raised_phase:phase find e
      | _ -> None)

let through_finally_wrappers is_member exn =
  Option.is_some (find_through_wrappers (fun _ e -> Option.some_if (is_member e) ()) exn)

let is_unwrapped_oom_or_interrupt = function Out_of_memory | Stdlib.Sys.Break -> true | _ -> false
let is_unwrapped_assert_or_stack = function Assert_failure _ | Stack_overflow -> true | _ -> false

let is_unwrapped_process_fatal exn =
  is_unwrapped_oom_or_interrupt exn || is_unwrapped_assert_or_stack exn
  || match exn with Link_floor_violation _ | Affine.Crosscheck_divergence _ -> true | _ -> false

let is_unwrapped_must_propagate exn =
  is_unwrapped_process_fatal exn
  || match exn with Utils.Invalid_config_value _ | Utils.Settings_changed _ -> true | _ -> false

let is_process_fatal = through_finally_wrappers is_unwrapped_process_fatal
let must_propagate = through_finally_wrappers is_unwrapped_must_propagate

(* [protect] makes a bare uncontainable [Cause_at] fatal; one beside a cleanup failure is fatal too
   (gh-ocannl-2821), or the generic path would contain it as [Unclassified]. *)
let wrapped_uncontainable_cause =
  find_through_wrappers (fun _ -> function
    | Cause_at (phase, cause) when uncontainable phase cause -> Some (phase, cause)
    | _ -> None)

(* What a fatal record reports for a wrapped failure, as it would for the evidence arriving bare: an
   uncontainable cause with its own phase, else the phase of the [Raised_at] around a payload that
   must propagate. [None] leaves the boundary's phase and no cause. *)
let fatal_evidence exn =
  match wrapped_uncontainable_cause exn with
  | Some (phase, cause) -> Some (phase, Some cause)
  | None ->
      find_through_wrappers
        (fun raised_phase e ->
          if is_unwrapped_must_propagate e then Option.map raised_phase ~f:(fun p -> (p, None))
          else None)
        exn

let is_compile_side = function
  | Lowering | Transform | Hardware_limits | Backend_codegen | Backend_compile | Backend_link ->
      true
  | Preflight | Launch | Sync -> false

(* gh-ocannl-564: this phase precedes the dispatch, so its failures prove the device did nothing —
   no partial write to bound, no lineage to condemn. The one phase always containable, strict or
   not. *)
let is_pre_dispatch = function
  | Preflight -> true
  | Lowering | Transform | Hardware_limits | Backend_codegen | Backend_compile | Backend_link
  | Launch | Sync ->
      false

let unclassified phase exn =
  {
    phase;
    cause =
      Unclassified
        { phase; exn_constructor = Stdlib.Printexc.exn_slot_name exn; detail = Exn.to_string exn };
    execution_effect = No_device_writes;
  }

let classify_raw ~strict ~classify_backend ~provenance ~phase ~candidate exn backtrace =
  (* The wrapper stays the exception, so a cleanup's failure is not lost. *)
  let fatal () =
    let phase, cause = Option.value (fatal_evidence exn) ~default:(phase, None) in
    Fatal { exn; backtrace; phase; candidate; cause }
  in
  (* The cache-replay exception covers the replay's own assertion only, contained so the stale entry
     is evicted: a wrapped one was raised with a cleanup failure, which a stale entry does not
     explain, so it is fatal under every provenance. *)
  let bare_replay_assert_or_stack =
    equal_provenance provenance Cache_replay && is_unwrapped_assert_or_stack exn
  in
  match exn with
  (* gh-ocannl-1332: a malformed registered setting is the configuration's failure, whatever
     candidate first read it and in whatever phase: contained as a decline -- the permissive
     compile-side branch below would -- the search runs on, crowning candidates that never read the
     key, as though the setting had been honored. *)
  | _ when must_propagate exn && not bare_replay_assert_or_stack -> fatal ()
  | _ when Option.is_some (wrapped_uncontainable_cause exn) -> fatal ()
  (* The two typed arms match a bare exception only (gh-ocannl-2821). Inside [Exn.Finally] the typed
     cause explains one of two failures and leaves the other unexplained; [Fun.Finally_raised]
     exposes only the cleanup's exception, so whether the body also failed is unknown. Either way
     the wrapper takes the generic path below, [Fatal] wherever an unrecognized failure is (a
     launch-side or strict phase), as the wrapped cache-replay assertion does. *)
  (* gh-ocannl-1326: typed at the allocator, so no backend classifier is consulted (HIP has none),
     and an allocation the device refused precedes any dispatch whatever the phase. *)
  | Device_memory_exhausted { requested; free; _ } ->
      Classified
        {
          phase;
          cause =
            Resource_exceeded
              {
                resource = Device_memory;
                requested;
                limit = free;
                detail = Stdlib.Printexc.to_string exn;
              };
          execution_effect = No_device_writes;
        }
  (* gh-ocannl-2134: typed at the host-side bound, so no backend classifier is consulted: the driver
     reported nothing, and its classifier must not read a host refusal as a backend error. *)
  | Wait_bound_expired { backend; _ } ->
      Classified
        {
          phase;
          cause =
            Backend_rejected
              {
                backend;
                stage = wait_bound_stage;
                severity = Expected;
                detail = Stdlib.Printexc.to_string exn;
              };
          execution_effect = Writes_may_have_occurred;
        }
  | _ when is_pre_dispatch phase ->
      (* Not routed through the backend (gh-ocannl-564): this validation is host-side and precedes
         every backend call, so a classifier answering [Writes_may_have_occurred] for an error it
         does not recognize would escalate a failure that provably wrote nothing. The [Fatal]
         default the other phases take is what condemned the lineage for a fixable mistake wherever
         [classify_failure] answers [None] — every C backend. *)
      Classified (unclassified phase exn)
  | _ -> (
      match classify_backend phase exn with
      (* The backend is handed the phase, so the phase it reports back is not independent evidence:
         pin it to where the failure was actually raised. *)
      | Some classified -> Classified { classified with phase }
      | None ->
          if bare_replay_assert_or_stack then Classified (unclassified phase exn)
          else if
            (not strict) && is_compile_side phase && not (equal_provenance provenance User_schedule)
          then Classified (unclassified phase exn)
          else fatal ())

let detail_of_cause = function
  | Illegal_schedule { detail; _ }
  | Unsupported { detail; _ }
  | Resource_exceeded { detail; _ }
  | Backend_rejected { detail; _ }
  | Unclassified { detail; _ }
  | Seed_evicted { detail; _ }
  | Not_dispatched { detail; _ } ->
      detail

let exception_of_cause cause =
  match cause with
  | Resource_exceeded _ | Backend_rejected { severity = Configuration; _ } ->
      Utils.User_error (detail_of_cause cause)
  | Backend_rejected { severity = Environment; _ } -> Failure (detail_of_cause cause)
  | Illegal_schedule _ | Unsupported _ | Backend_rejected _ | Unclassified _ | Seed_evicted _
  | Not_dispatched _ ->
      Invalid_argument (detail_of_cause cause)

(* The one judgment of a typed cause, raised ([protect]) or returned ([protect_result]). An
   uncontainable one is rendered into the public exception, as {!fatal_of_classified} does. Only
   that one takes a [backtrace]: a search declines candidates in bulk. *)
let failure_of_cause ?candidate ~backtrace phase cause =
  if uncontainable phase cause then
    let backtrace = backtrace () in
    Fatal { exn = exception_of_cause cause; backtrace; phase; candidate; cause = Some cause }
  else Classified { phase; cause; execution_effect = No_device_writes }

let protect ?strict ~classify_backend ~provenance ~phase ?candidate f =
  let strict = Option.value strict ~default:(Lazy.force strict_failure_classification) in
  match f () with
  | result -> Ok result
  | exception Cause_at (cause_phase, cause) ->
      Error
        (failure_of_cause ?candidate ~backtrace:Stdlib.Printexc.get_raw_backtrace cause_phase cause)
  | exception Raised_at (raised_phase, exn, backtrace) ->
      Error
        (classify_raw ~strict ~classify_backend ~provenance ~phase:raised_phase ~candidate exn
           backtrace)
  | exception exn ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      Error (classify_raw ~strict ~classify_backend ~provenance ~phase ~candidate exn backtrace)

let protect_result ?strict ~classify_backend ~provenance ~phase ?candidate f =
  match protect ?strict ~classify_backend ~provenance ~phase ?candidate f with
  | Ok (Ok result) -> Ok result
  | Ok (Error cause) ->
      let backtrace () = Stdlib.Printexc.get_callstack 16 in
      Error (failure_of_cause ?candidate ~backtrace phase cause)
  | Error failure -> Error failure

let tag phase f =
  match f () with
  | result -> result
  | exception (Cause_at _ as exn) ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      Stdlib.Printexc.raise_with_backtrace exn backtrace
  | exception (Raised_at _ as exn) ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      Stdlib.Printexc.raise_with_backtrace exn backtrace
  | exception exn ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      Stdlib.Printexc.raise_with_backtrace (Raised_at (phase, exn, backtrace)) backtrace

let raise_cause cause = raise (exception_of_cause cause)

let fatal_of_classified ?candidate (classified : classified_cause) =
  let exn = exception_of_cause classified.cause in
  let backtrace = Stdlib.Printexc.get_callstack 16 in
  { exn; backtrace; phase = classified.phase; candidate; cause = Some classified.cause }

let raise_failure = function
  | Classified { cause; _ } -> raise_cause cause
  | Fatal { exn; backtrace; _ } -> Stdlib.Printexc.raise_with_backtrace exn backtrace
