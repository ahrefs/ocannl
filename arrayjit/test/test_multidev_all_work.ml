(* Regression test for gh-ocannl-3076: [Schedulers.Multidev.all_work] must mark its returned event
   complete and unblock [sync] even when compiled with [-noassert].

   Uses a mock raw backend (no real memory), mirroring [test_multidev_error_propagation]. The
   checked-in [dune] stanza runs in the ordinary build (avoiding a source copy or a second build of
   [arrayjit.context]); a scratch build of the workspace with [-noassert] exercises the
   assertion-disabled scheduler and passes [--expect-noassert] to assert that assertions are
   stripped. Waiting on [sync] runs on a helper domain under a fixed deadline so a lost completion
   signal fails cleanly at the bound instead of hanging the test suite. *)

open Base

module Mock_raw = struct
  let name = "mockdev"
  let codegen_capabilities () = Ir.Backend_intf.no_codegen_capabilities

  type buffer_ptr = int

  let sexp_of_buffer_ptr = Int.sexp_of_t
  let get_used_memory () = 0
  let next = ref 0

  let alloc_pool_raw ~size_in_bytes:_ =
    Int.incr next;
    !next

  let free_pool_raw = None
  let memset_zero_raw _ptr ~offset:_ ~size_in_bytes:_ = ()
  let offset_buffer base ~bytes = base + bytes
  let buffer_to_buffer ~dst:_ ~src:_ ~size_in_bytes:_ = ()
  let host_to_buffer _nd ~dst:_ = ()
  let buffer_to_host _nd ~src:_ = ()
end

module Sched = Context.Backends.Schedulers.Multidev (Mock_raw)
module Domain = Stdlib.Domain [@warning "-3"]
module Mut = Stdlib.Mutex

let bound_seconds = 5.0

(* In OCaml, literal [assert false] has polymorphic type ['a] and is never stripped by [-noassert].
   Passing [false] through [Sys.opaque_identity] keeps the operand non-literal so [-noassert] drops
   the assertion while an ordinary build raises [Assert_failure]. *)
let assertions_disabled () =
  try
    assert (Stdlib.Sys.opaque_identity false);
    true
  with Assert_failure _ -> false

let () =
  let expect_noassert = Array.exists Stdlib.Sys.argv ~f:(String.equal "--expect-noassert") in
  if expect_noassert then Verdict.p "assertions are disabled in this build" (assertions_disabled ());
  let dev = Sched.get_device ~ordinal:0 in
  let gate_mut = Mut.create () in
  let gate_cond = Stdlib.Condition.create () in
  let gate_open = ref false in
  let started = Atomic.make false in
  let ran = Atomic.make false in
  Sched.schedule_task dev
    (Ir.Task.Task
       {
         context_lifetime = ();
         description = "all_work witness";
         work =
           (fun () ->
             Atomic.set started true;
             Mut.lock gate_mut;
             while not !gate_open do
               Stdlib.Condition.wait gate_cond gate_mut
             done;
             Mut.unlock gate_mut;
             Atomic.set ran true);
       });
  let ev = Sched.all_work dev in
  let started_in_time = Utils.poll_within ~seconds:bound_seconds (fun () -> Atomic.get started) in
  let pending_while_blocked = started_in_time && not (Sched.is_done ev) in
  let sync_returned = Atomic.make false in
  let sync_error = Atomic.make None in
  let waiter =
    Domain.spawn (fun () ->
        try
          Sched.sync ev;
          Atomic.set sync_returned true
        with e -> Atomic.set sync_error (Some e))
  in
  Mut.lock gate_mut;
  gate_open := true;
  Stdlib.Condition.broadcast gate_cond;
  Mut.unlock gate_mut;
  let event_done_in_time = ref false in
  let sync_ok_in_time = ref false in
  let sync_err_in_time = ref None in
  ignore
    (Utils.poll_within ~seconds:bound_seconds (fun () ->
         let done_now = Sched.is_done ev in
         let returned_now = Atomic.get sync_returned in
         let err_now = Atomic.get sync_error in
         event_done_in_time := done_now;
         sync_ok_in_time := returned_now;
         sync_err_in_time := err_now;
         done_now && (returned_now || Option.is_some err_now))
      : bool);
  if !sync_ok_in_time || Option.is_some !sync_err_in_time then Domain.join waiter;
  let sync_detail () =
    match !sync_err_in_time with
    | Some e -> "raised " ^ Exn.to_string e
    | None -> Printf.sprintf "timed out after %.1fs" bound_seconds
  in
  Verdict.p "all_work event stays pending while earlier work is blocked" pending_while_blocked;
  Verdict.p "preceding task ran before all_work completes" (Atomic.get ran);
  Verdict.p
    ~detail:(fun () -> Printf.sprintf "is_done still false after %.1fs" bound_seconds)
    "all_work event completes within bound" !event_done_in_time;
  Verdict.p ~detail:sync_detail "sync on all_work event returns within bound" !sync_ok_in_time
