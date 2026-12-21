(* gh-ocannl-2547, gh-ocannl-2571: [Backends.finalize] runs [ctx.release_hooks] outside
   [ctx.finalized]'s pool cleanup so a failing hook leaves pools freed while remaining queued for
   retry. Upload forks share [release_hooks] across independent [finalized] flags and can be
   released concurrently from different domains, and two domains can concurrently retry a finalized
   context or first finalize the same context. [Context.release] also retires ledger bookkeeping and
   [minted_holds] after [Backends.finalize], serialized under [ledger.release_mutex] so concurrent
   releases cannot double-decrement an adopted ancestor's holder count while a sibling still holds
   it.

   Scenarios 1-10 run on [multidev_cc] and [cc] using the existing [Resource_fault_injection]
   ([Graph_exec_before_destroy], [Finalize_before_await], [Finalize_before_free],
   [To_host_before_copy]) seams, with bounded monotonic waits ([Utils.poll_within]), strict barrier
   completion checks, and direct mutex-exclusion probes so no lost hook can hang the test: (1)
   deterministic in-flight retry on an already-finalized [multidev_cc] context, (2) deterministic
   in-flight concurrent release of two real [init_from_host] upload forks on [multidev_cc], (3)
   250-trial stress race on concurrent failing upload-fork retries on [multidev_cc], (4) multi-hook
   partial failure ([h_ok; h_fail; h_fail2]) plus an uninjected concurrent control on [multidev_cc],
   (5) concurrent first-time release of two unfinalized [init_from_host] upload forks on [cc] with
   an in-cleanup [Finalize_before_free] handshake, (6) concurrent first-time finalization of the
   same unfinalized [cc] context while cleanup fails at [Finalize_before_await], (7) concurrent
   two-domain [Context.release] on [multidev_cc] with [Context.add_release_hook],
   [Context.adopt_ancestor], and a live sibling upload fork, (8) concurrent failing
   [Context.release] cleanups on [cc] proving [finalized] is never set provisionally and neither
   ledger nor adopted ancestor is retired while a retry cleanup is in progress, (9)
   [Context.add_release_hook] racing final [Context.release] on [multidev_cc], proving live-check
   and insertion share [hooks_mutex] (zero stranded hooks), and (10) a buffer operation
   ([Context.get_values]) starting on the handle or a descendant while [Context.release] is paused
   at [Finalize_before_free], proving [finalizing] refuses backend entry during teardown while
   clearing cleanly if cleanup raises.

   Scenario 11 (CUDA/HIP hardware-gated leg, gh-ocannl-2571) exercises real CUDA/HIP
   [destroy_graphs] release hooks concurrently across multi-domain upload forks: (11a) deterministic
   in-flight partial [Graph_exec_before_destroy] failure across two cached graph execs verifying
   [graph_cache.lock] is free while [destroy_graphs] is paused under [hooks_mutex], live upload-fork
   reads succeed, a concurrent [Context.add_release_hook] probe and sibling [Context.release] wait
   behind [hooks_mutex], and the sibling retries only the failed exec key; (11b) 20-trial concurrent
   failing upload-fork stress race proving zero dropped hooks, exact per-domain injected failures,
   and zero leaked graph execs; (11c) an uninjected concurrent upload-fork control proving exact
   single destruction; (11d, gh-ocannl-2727) a sibling fork recapturing the key whose destruction is
   failing, proving the failed exec stays owned beside the replacement until a retry destroys both;
   and (11e, gh-ocannl-2727) a surviving fork's capture after its sibling's successful release,
   proving the survivor's own release destroys it while the sibling's repeated release leaves it
   alone.

   Scenario 12 (gh-ocannl-2807) runs single-domain through [Context] on the ambient backend and on
   [multidev_cc]: a [Context.add_release_hook] registration belongs to the release unit it was
   registered on, so (12a) neither the first nor a repeated release of an upload fork runs a hook
   its live sibling registered before or after that release, (12b) a hook runs at its own unit's
   release through any value of the unit and not at the release of a fork taken after the
   registration, and (12c) a hook that raised is retried by its own unit's repeated release, never
   by a sibling's. *)

open Base
open Verdict.Claims
module BI = Ir.Backend_intf
module FI = Ir.Resource_fault_injection
module AC = Ir.Alloc_census
module Idx = Ir.Indexing
module Backends = Context.Backends

let tol _ = 1e-5
let count ctx field = Option.value ~default:0 (Ll_test.debug_counter ctx field)

let two_segments ~static_indices (o : Ir.Low_level.optimized) =
  let stmts =
    List.filter (Ir.Low_level.flat_lines [ o.llc ]) ~f:(function
      | Ir.Low_level.Comment _ | Ir.Low_level.Noop -> false
      | _ -> true)
  in
  let n = List.length stmts in
  let first = Int.max 1 (n / 2) in
  let _, tuples =
    Ir.Schedule.or_raise_transform
      (Ir.Schedule.fission_replay
         ~plan:[ (`Solo, first); (`Solo, n - first) ]
         ~schedule:(fun _ _ -> Ok None)
         ~preset:(fun _ -> Ok [])
         ~zero_sched:(fun _ -> [])
         ~static_indices o)
  in
  List.map tuples ~f:(fun (_, _, _, post) -> post)

type gate_state = Pending | Entered | Exited

let make_gate () = Atomic.make Pending
let mark_entered g = Atomic.set g Entered
let mark_exited g = ignore (Atomic.compare_and_set g Pending Exited : bool)

let await_entered ~seconds g =
  ignore
    (Utils.poll_within ~seconds (fun () ->
         match Atomic.get g with Pending -> false | Entered | Exited -> true)
      : bool);
  match Atomic.get g with Entered -> true | Pending | Exited -> false

let await_flag ~seconds flag = Utils.poll_within ~seconds (fun () -> Atomic.get flag)

let mutex_held_by_other m =
  if Stdlib.Mutex.try_lock m then (
    Stdlib.Mutex.unlock m;
    false)
  else true

let make_barrier () =
  let arrived = Atomic.make 0 in
  fun () ->
    ignore (Atomic.fetch_and_add arrived 1 : int);
    Utils.poll_within ~seconds:5.0 (fun () -> Atomic.get arrived >= 2)

let catch_exn f = match f () with () -> Ok () | exception Failure msg -> Error msg

let catch_finalize (type d r e) ((module B) : (d, r, e) Backends.backend_module) c =
  catch_exn (fun () -> Backends.finalize (module B) c)

let catch_context_release ctx = catch_exn (fun () -> Context.release ctx)

type inflight_result = {
  a_entered : bool;
  lock_held : bool;
  b_reached : bool;
  b_returned_early : bool;
  res_a : (unit, string) Result.t;
  res_b : (unit, string) Result.t;
}

(* Shared two-domain in-flight rendezvous fixture: - Domain A runs [run_a ~on_enter]; when its
   target seam fires, it calls [on_enter ()] which marks entry, waits (monotonic 5 s bound) for
   Domain B to reach the release gate, and polls (monotonic 50 ms bound) to detect any early return
   or premature hook execution while Domain A is still in flight. - Domain B awaits entry (or Domain
   A's exit if the hook was lost, preventing a hang), optionally probes [lock] with
   [Mutex.try_lock], signals the gate (unless [signal_b_inside_run_b] defers the signal to an
   in-finalize seam), and runs [run_b ~signal_gate]. *)
let run_inflight_retry ?lock ?(signal_b_inside_run_b = false) ?(early_predicate = fun () -> false)
    ~run_a ~run_b () =
  let a_gate = make_gate () in
  let b_at_gate = Atomic.make false in
  let b_returned = Atomic.make false in
  let b_reached = Atomic.make false in
  let b_returned_early = Atomic.make false in
  let dom_b =
    Stdlib.Domain.spawn (fun () ->
        let a_entered = await_entered ~seconds:5.0 a_gate in
        if not a_entered then (
          Atomic.set b_at_gate true;
          Atomic.set b_returned true;
          (false, false, Ok ()))
        else
          let lock_held = Option.value_map lock ~default:true ~f:mutex_held_by_other in
          let res =
            Exn.protect
              ~finally:(fun () ->
                Atomic.set b_at_gate true;
                Atomic.set b_returned true)
              ~f:(fun () ->
                if not signal_b_inside_run_b then Atomic.set b_at_gate true;
                run_b ~signal_gate:(fun () -> Atomic.set b_at_gate true))
          in
          (true, lock_held, res))
  in
  let res_a =
    Exn.protect
      ~finally:(fun () -> mark_exited a_gate)
      ~f:(fun () ->
        run_a ~on_enter:(fun () ->
            mark_entered a_gate;
            Atomic.set b_reached (await_flag ~seconds:5.0 b_at_gate);
            Atomic.set b_returned_early
              (Utils.poll_within ~seconds:0.05 (fun () ->
                   Atomic.get b_returned || early_predicate ()))))
  in
  let a_entered, lock_held, res_b = Stdlib.Domain.join dom_b in
  {
    a_entered;
    lock_held;
    b_reached = Atomic.get b_reached;
    b_returned_early = Atomic.get b_returned_early;
    res_a;
    res_b;
  }

let make_hook ~device_id ~routine ~key ~attempts ~succeeded ~overlap_detected () =
  let in_hook = Atomic.make false in
  fun () ->
    if Atomic.exchange in_hook true then Atomic.set overlap_detected true;
    Exn.protect
      ~finally:(fun () -> Atomic.set in_hook false)
      ~f:(fun () ->
        Atomic.incr attempts;
        FI.hit
          ~artifact:(FI.Graph_capture { device_id; routine; key = Some key })
          FI.Graph_exec_before_destroy;
        Atomic.incr succeeded)

let make_node = Ll_test.node_factory ~first_id:254700 ~dims:[| 4 |] ()

let make_nd ?(offset = 0) label =
  Ir.Ndarray.init_array ~debug:label Ir.Ops.single ~dims:[| 4 |] ~padding:None ~f:(fun i ->
      Float.of_int (i.(0) + 1 + offset))

let () =
  let wrapped = Backends.make_context Backends.Multidev_cc in
  let backend_name = Backends.backend_name (Backends.wrapped_backend wrapped) in
  p "test runs on multidev_cc" (String.equal backend_name "multidev_cc");
  Backends.query wrapped
    {
      q =
        (fun (type d r e) ((module B) : (d, r, e) Backends.backend_module) root ->
          let device_id = root.BI.device.device_id in
          let ac0 = AC.snapshot () in

          (* Scenario 1: deterministic in-flight concurrent retry on a finalized context. *)
          let () =
            let c = B.make_child root in
            let attempts = Atomic.make 0 in
            let succeeded = Atomic.make 0 in
            let overlap = Atomic.make false in
            let hook =
              make_hook ~device_id ~routine:"rh_inflight" ~key:"k1" ~attempts ~succeeded
                ~overlap_detected:overlap ()
            in
            BI.add_release_hook c.BI.release_hooks hook;
            (* Initial finalize commits [finalized = true], while the hook fails and stays queued.
               Snapshot [c.finalized] immediately before any retry call. *)
            let initial_res =
              FI.with_event_callback
                (fun ev ->
                  if FI.equal_point ev.point FI.Graph_exec_before_destroy then
                    failwith "rh_inflight initial failure")
                ~f:(fun () -> catch_finalize (module B) c)
            in
            let finalized_after_initial = Atomic.get c.BI.finalized in
            let r =
              run_inflight_retry ~lock:c.BI.release_hooks.hooks_mutex
                ~run_a:(fun ~on_enter ->
                  FI.with_event_callback
                    (fun ev ->
                      if FI.equal_point ev.point FI.Graph_exec_before_destroy then (
                        on_enter ();
                        failwith "rh_inflight domain A failure"))
                    ~f:(fun () -> catch_finalize (module B) c))
                ~run_b:(fun ~signal_gate:_ ->
                  FI.with_event_callback (fun _ -> ()) ~f:(fun () -> catch_finalize (module B) c))
                ()
            in
            let attempts_after_pair = Atomic.get attempts in
            let succeeded_after_pair = Atomic.get succeeded in
            let res_third = catch_finalize (module B) c in
            let attempts_after_third = Atomic.get attempts in
            Stdio.eprintf
              "(not part of the golden) scenario1: initial=%s a=%s b=%s attempts=%d->%d succeeded=%d\n\
               %!"
              (match initial_res with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match r.res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match r.res_b with Ok () -> "ok" | Error m -> "err:" ^ m)
              attempts_after_pair attempts_after_third succeeded_after_pair;
            p "scenario 1 (finalized retry): initial finalize commits flag and reports hook failure"
              (finalized_after_initial
              &&
              match initial_res with
              | Error msg -> String.equal msg "rh_inflight initial failure"
              | Ok () -> false);
            p "scenario 1 (finalized retry): failing domain holds hooks_mutex and reports failure"
              (r.a_entered && r.lock_held && r.b_reached && (not r.b_returned_early)
              &&
              match r.res_a with
              | Error msg -> String.equal msg "rh_inflight domain A failure"
              | Ok () -> false);
            p "scenario 1 (finalized retry): concurrent domain waits, retries failed hook, succeeds"
              (Result.is_ok r.res_b && succeeded_after_pair = 1 && attempts_after_pair = 3);
            p "scenario 1 (finalized retry): no concurrent overlap and third finalize is a no-op"
              ((not (Atomic.get overlap))
              && Result.is_ok res_third
              && attempts_after_third = attempts_after_pair)
          in

          (* Scenario 2: deterministic in-flight concurrent release of two upload forks.
             [Multidev.await] asserts [Domain.is_main_domain ()], so the main domain finalizes [f1]
             (running [cleanup ()] and entering [run_release_hooks ()]) while [f2] was already
             pool-finalized on the main domain (with the hook failing) and is retried concurrently
             from the spawned domain. Both forks have distinct [finalized] flags and share
             [release_hooks]. *)
          let () =
            let c = B.make_child root in
            let attempts = Atomic.make 0 in
            let succeeded = Atomic.make 0 in
            let overlap = Atomic.make false in
            let hook =
              make_hook ~device_id ~routine:"rh_fork" ~key:"k_fork" ~attempts ~succeeded
                ~overlap_detected:overlap ()
            in
            BI.add_release_hook c.BI.release_hooks hook;
            let tn1 = make_node "rh_fork_a" in
            let tn2 = make_node "rh_fork_b" in
            let nd = make_nd "rh_fork_nd" in
            let f1 = B.init_from_host c tn1 nd in
            let f2 = B.init_from_host c tn2 nd in
            let forks_distinct_finalized = not (phys_equal f1.BI.finalized f2.BI.finalized) in
            let forks_share_hooks = phys_equal f1.BI.release_hooks f2.BI.release_hooks in
            let f2_init_res =
              FI.with_event_callback
                (fun ev ->
                  if FI.equal_point ev.point FI.Graph_exec_before_destroy then
                    failwith "rh_fork f2 initial failure")
                ~f:(fun () -> catch_finalize (module B) f2)
            in
            let f2_finalized_after_initial = Atomic.get f2.BI.finalized in
            let r =
              run_inflight_retry ~lock:f2.BI.release_hooks.hooks_mutex
                ~run_a:(fun ~on_enter ->
                  FI.with_event_callback
                    (fun ev ->
                      if FI.equal_point ev.point FI.Graph_exec_before_destroy then (
                        on_enter ();
                        failwith "rh_fork domain A failure"))
                    ~f:(fun () -> catch_finalize (module B) f1))
                ~run_b:(fun ~signal_gate:_ ->
                  FI.with_event_callback (fun _ -> ()) ~f:(fun () -> catch_finalize (module B) f2))
                ()
            in
            let attempts_after_pair = Atomic.get attempts in
            let succeeded_after_pair = Atomic.get succeeded in
            let res_third = catch_finalize (module B) f1 in
            let attempts_after_third = Atomic.get attempts in
            Stdio.eprintf
              "(not part of the golden) scenario2: f2_init=%s a=%s b=%s attempts=%d->%d succeeded=%d\n\
               %!"
              (match f2_init_res with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match r.res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match r.res_b with Ok () -> "ok" | Error m -> "err:" ^ m)
              attempts_after_pair attempts_after_third succeeded_after_pair;
            p "scenario 2 (upload forks): forks have distinct finalized flags and share hooks"
              (forks_distinct_finalized && forks_share_hooks && f2_finalized_after_initial
              &&
              match f2_init_res with
              | Error msg -> String.equal msg "rh_fork f2 initial failure"
              | Ok () -> false);
            p "scenario 2 (upload forks): failing fork reports error and sibling retries to success"
              (r.a_entered && r.lock_held && r.b_reached && (not r.b_returned_early)
              && (match r.res_a with
                | Error msg -> String.equal msg "rh_fork domain A failure"
                | Ok () -> false)
              && Result.is_ok r.res_b && succeeded_after_pair = 1 && attempts_after_pair = 3);
            p "scenario 2 (upload forks): no overlap and post-success finalize is a no-op"
              ((not (Atomic.get overlap))
              && Result.is_ok res_third
              && attempts_after_third = attempts_after_pair)
          in

          (* Scenario 3: stress race on concurrent failing upload-fork retries. Both upload forks
             [f1] and [f2] are pool-finalized on the main domain (with the shared hook failing so it
             stays queued), so both domains enter [run_release_hooks] at the same instant behind the
             barrier without [cleanup ()] skewing their timing. Both domains fail the hook;
             afterwards a sequential uninjected finalize must still find and run the hook in every
             single trial (zero permanently dropped hooks), neither failing domain may silently
             return [Ok ()], the hook must never overlap with itself, and every trial must meet at
             the barrier without timing out. *)
          let () =
            let trials = 250 in
            let dropped = ref 0 in
            let silent_ok = ref 0 in
            let overlaps = ref 0 in
            let bad_attempt_counts = ref 0 in
            let barrier_timeouts = ref 0 in
            let nd = make_nd "rh_stress_nd" in
            for i = 0 to trials - 1 do
              let c = B.make_child root in
              let attempts = Atomic.make 0 in
              let succeeded = Atomic.make 0 in
              let overlap = Atomic.make false in
              let hook =
                make_hook ~device_id ~routine:"rh_stress" ~key:(Int.to_string i) ~attempts
                  ~succeeded ~overlap_detected:overlap ()
              in
              BI.add_release_hook c.BI.release_hooks hook;
              let tn1 = make_node ("rh_stress_a_" ^ Int.to_string i) in
              let tn2 = make_node ("rh_stress_b_" ^ Int.to_string i) in
              let f1 = B.init_from_host c tn1 nd in
              let f2 = B.init_from_host c tn2 nd in
              ignore
                (FI.with_event_callback
                   (fun ev ->
                     if FI.equal_point ev.point FI.Graph_exec_before_destroy then
                       failwith "rh_stress init f1")
                   ~f:(fun () -> catch_finalize (module B) f1)
                  : (unit, string) Result.t);
              ignore
                (FI.with_event_callback
                   (fun ev ->
                     if FI.equal_point ev.point FI.Graph_exec_before_destroy then
                       failwith "rh_stress init f2")
                   ~f:(fun () -> catch_finalize (module B) f2)
                  : (unit, string) Result.t);
              let barrier = make_barrier () in
              let spin_fail label (ev : FI.event) =
                if FI.equal_point ev.point FI.Graph_exec_before_destroy then (
                  for _ = 1 to 200 do
                    Stdlib.Domain.cpu_relax ()
                  done;
                  failwith label)
              in
              let dom_b =
                Stdlib.Domain.spawn (fun () ->
                    let b_ok = barrier () in
                    let res =
                      FI.with_event_callback (spin_fail "rh_stress B") ~f:(fun () ->
                          catch_finalize (module B) f2)
                    in
                    (b_ok, res))
              in
              let a_ok = barrier () in
              let res_a =
                FI.with_event_callback (spin_fail "rh_stress A") ~f:(fun () ->
                    catch_finalize (module B) f1)
              in
              let b_ok, res_b = Stdlib.Domain.join dom_b in
              if not (a_ok && b_ok) then Int.incr barrier_timeouts;
              if Result.is_ok res_a || Result.is_ok res_b then Int.incr silent_ok;
              if Atomic.get overlap then Int.incr overlaps;
              (* Cleanup retry with no fault injection: must run the preserved failed hook once. *)
              let res_cleanup = catch_finalize (module B) f1 in
              if (not (Result.is_ok res_cleanup)) || Atomic.get succeeded <> 1 then Int.incr dropped;
              if Atomic.get attempts <> 5 then Int.incr bad_attempt_counts
            done;
            Stdio.eprintf
              "(not part of the golden) scenario3 (%d trials): dropped=%d silent_ok=%d overlaps=%d \
               bad_attempts=%d barrier_timeouts=%d\n\
               %!"
              trials !dropped !silent_ok !overlaps !bad_attempt_counts !barrier_timeouts;
            p "scenario 3 (stress): zero failed hooks dropped across concurrent fork releases"
              (!dropped = 0);
            p "scenario 3 (stress): neither failing domain silently returned ok" (!silent_ok = 0);
            p
              "scenario 3 (stress): all barriers met, zero overlaps, and exact retry count per \
               trial"
              (!barrier_timeouts = 0 && !overlaps = 0 && !bad_attempt_counts = 0)
          in

          (* Scenario 4: multi-hook partial failure under concurrent retry + uninjected control. *)
          let () =
            let c = B.make_child root in
            let ok_attempts = Atomic.make 0 in
            let ok_succeeded = Atomic.make 0 in
            let fail_attempts = Atomic.make 0 in
            let fail_succeeded = Atomic.make 0 in
            let overlap = Atomic.make false in
            let h_ok =
              make_hook ~device_id ~routine:"rh_multi" ~key:"ok" ~attempts:ok_attempts
                ~succeeded:ok_succeeded ~overlap_detected:overlap ()
            in
            let h_fail =
              make_hook ~device_id ~routine:"rh_multi" ~key:"fail" ~attempts:fail_attempts
                ~succeeded:fail_succeeded ~overlap_detected:overlap ()
            in
            (* Push [h_fail2], [h_fail], then [h_ok] so execution order is [h_ok], [h_fail],
               [h_fail2]. On Domain A, [h_ok] succeeds while both [h_fail] and [h_fail2] fail;
               Domain A must report the first failure ([h_fail]), and Domain B must retry ONLY
               [h_fail] and [h_fail2] in order until both succeed. *)
            let fail2_attempts = Atomic.make 0 in
            let fail2_succeeded = Atomic.make 0 in
            let retry_order = ref [] in
            let h_fail2 =
              make_hook ~device_id ~routine:"rh_multi" ~key:"fail2" ~attempts:fail2_attempts
                ~succeeded:fail2_succeeded ~overlap_detected:overlap ()
            in
            BI.add_release_hook c.BI.release_hooks h_fail2;
            BI.add_release_hook c.BI.release_hooks h_fail;
            BI.add_release_hook c.BI.release_hooks h_ok;
            let r =
              run_inflight_retry ~lock:c.BI.release_hooks.hooks_mutex
                ~run_a:(fun ~on_enter ->
                  FI.with_event_callback
                    (fun ev ->
                      match (ev.point, ev.artifact) with
                      | FI.Graph_exec_before_destroy, FI.Graph_capture { key = Some "fail"; _ } ->
                          on_enter ();
                          failwith "rh_multi h_fail failure"
                      | FI.Graph_exec_before_destroy, FI.Graph_capture { key = Some "fail2"; _ } ->
                          failwith "rh_multi h_fail2 failure"
                      | _ -> ())
                    ~f:(fun () -> catch_finalize (module B) c))
                ~run_b:(fun ~signal_gate:_ ->
                  FI.with_event_callback
                    (fun ev ->
                      match (ev.point, ev.artifact) with
                      | FI.Graph_exec_before_destroy, FI.Graph_capture { key = Some k; _ } ->
                          retry_order := k :: !retry_order
                      | _ -> ())
                    ~f:(fun () -> catch_finalize (module B) c))
                ()
            in
            let ok_after_pair = Atomic.get ok_attempts in
            let fail_attempts_after_pair = Atomic.get fail_attempts in
            let fail_succeeded_after_pair = Atomic.get fail_succeeded in
            let fail2_attempts_after_pair = Atomic.get fail2_attempts in
            let fail2_succeeded_after_pair = Atomic.get fail2_succeeded in
            let res_third = catch_finalize (module B) c in
            let ok_after_third = Atomic.get ok_attempts in
            let fail_after_third = Atomic.get fail_attempts in
            let fail2_after_third = Atomic.get fail2_attempts in
            let retry_order = List.rev !retry_order in
            Stdio.eprintf
              "(not part of the golden) scenario4: ok=%d->%d/%d fail=%d->%d/%d fail2=%d->%d/%d \
               retry_order=%s a=%s b=%s\n\
               %!"
              ok_after_pair ok_after_third (Atomic.get ok_succeeded) fail_attempts_after_pair
              fail_after_third fail_succeeded_after_pair fail2_attempts_after_pair fail2_after_third
              fail2_succeeded_after_pair
              (String.concat ~sep:"," retry_order)
              (match r.res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match r.res_b with Ok () -> "ok" | Error m -> "err:" ^ m);
            p "scenario 4 (multi-hook): succeeding hook runs exactly once, never re-run on retry"
              (ok_after_pair = 1 && ok_after_third = 1 && Atomic.get ok_succeeded = 1);
            p
              "scenario 4 (multi-hook): both failing hooks retry in order with first failure \
               reported"
              (r.a_entered && r.lock_held && r.b_reached && (not r.b_returned_early)
              && (match r.res_a with
                | Error msg -> String.equal msg "rh_multi h_fail failure"
                | Ok () -> false)
              && Result.is_ok r.res_b && Result.is_ok res_third && fail_attempts_after_pair = 2
              && fail_succeeded_after_pair = 1
              && fail_after_third = fail_attempts_after_pair
              && fail2_attempts_after_pair = 2 && fail2_succeeded_after_pair = 1
              && fail2_after_third = fail2_attempts_after_pair
              && List.equal String.equal retry_order [ "fail"; "fail2" ]
              && not (Atomic.get overlap));

            (* Uninjected control: concurrent two-domain release with two succeeding hooks on two
               upload forks sharing [release_hooks] ([f2] pre-finalized with no hooks yet so the
               spawned domain never calls [Multidev.await]). *)
            let c_ctrl = B.make_child root in
            let tn_c1 = make_node "rh_ctrl_a" in
            let tn_c2 = make_node "rh_ctrl_b" in
            let nd_c = make_nd "rh_ctrl_nd" in
            let f_ctrl1 = B.init_from_host c_ctrl tn_c1 nd_c in
            let f_ctrl2 = B.init_from_host c_ctrl tn_c2 nd_c in
            Backends.finalize (module B) f_ctrl2;
            let ctrl1_attempts = Atomic.make 0 in
            let ctrl1_succeeded = Atomic.make 0 in
            let ctrl2_attempts = Atomic.make 0 in
            let ctrl2_succeeded = Atomic.make 0 in
            let ctrl_overlap = Atomic.make false in
            let h1 =
              make_hook ~device_id ~routine:"rh_ctrl" ~key:"c1" ~attempts:ctrl1_attempts
                ~succeeded:ctrl1_succeeded ~overlap_detected:ctrl_overlap ()
            in
            let h2 =
              make_hook ~device_id ~routine:"rh_ctrl" ~key:"c2" ~attempts:ctrl2_attempts
                ~succeeded:ctrl2_succeeded ~overlap_detected:ctrl_overlap ()
            in
            BI.add_release_hook f_ctrl1.BI.release_hooks h1;
            BI.add_release_hook f_ctrl1.BI.release_hooks h2;
            let barrier = make_barrier () in
            let dom_b =
              Stdlib.Domain.spawn (fun () ->
                  let b_ok = barrier () in
                  (b_ok, catch_finalize (module B) f_ctrl2))
            in
            let a_ok = barrier () in
            let res_a = catch_finalize (module B) f_ctrl1 in
            let b_ok, res_b = Stdlib.Domain.join dom_b in
            let res_third = catch_finalize (module B) f_ctrl1 in
            p "control (uninjected concurrent): each hook runs exactly once with no overlap"
              (a_ok && b_ok && Result.is_ok res_a && Result.is_ok res_b && Result.is_ok res_third
              && Atomic.get ctrl1_attempts = 1
              && Atomic.get ctrl1_succeeded = 1
              && Atomic.get ctrl2_attempts = 1
              && Atomic.get ctrl2_succeeded = 1
              && not (Atomic.get ctrl_overlap))
          in

          let ac1 = AC.snapshot () in
          p "all test pools and contexts were cleanly released (zero live working-pool leak)"
            (ac1.AC.live_working_pools = ac0.AC.live_working_pools
            && ac1.AC.contexts_created - ac1.AC.contexts_released
               = ac0.AC.contexts_created - ac0.AC.contexts_released));
    };

  (* Scenarios 5 & 6 (cc): [Sync.await] permits both domains to enter the [CAS finalized false true]
     cleanup branch concurrently. *)
  let cc_wrapped = Backends.make_context Backends.Cc in
  let cc_name = Backends.backend_name (Backends.wrapped_backend cc_wrapped) in
  p "scenarios 5 and 6 run on cc" (String.equal cc_name "cc");
  Backends.query cc_wrapped
    {
      q =
        (fun (type d r e) ((module B) : (d, r, e) Backends.backend_module) root ->
          let device_id = root.BI.device.device_id in
          let ac0 = AC.snapshot () in

          (* Scenario 5: concurrent two-domain first-time release of two UNFINALIZED upload forks
             sharing [release_hooks]. Domain B signals from inside [Finalize_before_free] (during
             its own pool cleanup, immediately before [run_release_hooks]) while Domain A holds
             [hooks_mutex] inside the failing hook. *)
          let () =
            let c = B.make_child root in
            let attempts = Atomic.make 0 in
            let succeeded = Atomic.make 0 in
            let overlap = Atomic.make false in
            let hook =
              make_hook ~device_id ~routine:"rh_cc_unfinalized" ~key:"k_cc" ~attempts ~succeeded
                ~overlap_detected:overlap ()
            in
            BI.add_release_hook c.BI.release_hooks hook;
            let tn1 = make_node "rh_cc_a" in
            let tn2 = make_node "rh_cc_b" in
            let nd = make_nd "rh_cc_nd" in
            let f1 = B.init_from_host c tn1 nd in
            let f2 = B.init_from_host c tn2 nd in
            let r =
              run_inflight_retry ~lock:f2.BI.release_hooks.hooks_mutex ~signal_b_inside_run_b:true
                ~run_a:(fun ~on_enter ->
                  FI.with_event_callback
                    (fun ev ->
                      if FI.equal_point ev.point FI.Graph_exec_before_destroy then (
                        on_enter ();
                        failwith "rh_cc_unfinalized domain A failure"))
                    ~f:(fun () -> catch_finalize (module B) f1))
                ~run_b:(fun ~signal_gate ->
                  FI.with_event_callback
                    (fun ev ->
                      if FI.equal_point ev.point FI.Finalize_before_free then signal_gate ())
                    ~f:(fun () -> catch_finalize (module B) f2))
                ()
            in
            let attempts_after_pair = Atomic.get attempts in
            let succeeded_after_pair = Atomic.get succeeded in
            let res_third = catch_finalize (module B) f1 in
            let attempts_after_third = Atomic.get attempts in
            Stdio.eprintf
              "(not part of the golden) scenario5 (cc): a=%s b=%s attempts=%d->%d succeeded=%d\n%!"
              (match r.res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match r.res_b with Ok () -> "ok" | Error m -> "err:" ^ m)
              attempts_after_pair attempts_after_third succeeded_after_pair;
            p
              "scenario 5 (cc unfinalized forks): concurrent first-time fork releases serialize \
               and retry failed hook to success"
              (r.a_entered && r.lock_held && r.b_reached && (not r.b_returned_early)
              && (match r.res_a with
                | Error msg -> String.equal msg "rh_cc_unfinalized domain A failure"
                | Ok () -> false)
              && Result.is_ok r.res_b && Result.is_ok res_third && succeeded_after_pair = 1
              && attempts_after_pair = 2
              && attempts_after_third = attempts_after_pair
              && not (Atomic.get overlap))
          in

          (* Scenario 6: two domains concurrently first-finalize the SAME unfinalized context while
             pool cleanup fails at [Finalize_before_await]. [finalize_mutex] must keep Domain B from
             running [release_hooks] while Domain A's cleanup is in flight or after it rolls back
             [finalized = false]. *)
          let () =
            let c = B.make_child root in
            let tn = make_node "rh_cleanup_race_a" in
            let nd = make_nd "rh_cleanup_race_nd" in
            let f = B.init_from_host c tn nd in
            let attempts = Atomic.make 0 in
            let succeeded = Atomic.make 0 in
            let overlap = Atomic.make false in
            let hook =
              make_hook ~device_id ~routine:"rh_cleanup_race" ~key:"k_cleanup" ~attempts ~succeeded
                ~overlap_detected:overlap ()
            in
            BI.add_release_hook f.BI.release_hooks hook;
            let r =
              run_inflight_retry ~lock:f.BI.finalize_mutex
                ~early_predicate:(fun () -> Atomic.get attempts > 0)
                ~run_a:(fun ~on_enter ->
                  FI.with_event_callback
                    (fun ev ->
                      if FI.equal_point ev.point FI.Finalize_before_await then (
                        on_enter ();
                        failwith "rh_cleanup_race domain A await failure"))
                    ~f:(fun () -> catch_finalize (module B) f))
                ~run_b:(fun ~signal_gate:_ ->
                  FI.with_event_callback
                    (fun ev ->
                      if FI.equal_point ev.point FI.Finalize_before_await then
                        failwith "rh_cleanup_race domain B await failure")
                    ~f:(fun () -> catch_finalize (module B) f))
                ()
            in
            let finalized_after_fail = Atomic.get f.BI.finalized in
            let attempts_after_fail = Atomic.get attempts in
            let res_commit = catch_finalize (module B) f in
            let finalized_after_commit = Atomic.get f.BI.finalized in
            let attempts_after_commit = Atomic.get attempts in
            let succeeded_after_commit = Atomic.get succeeded in
            Stdio.eprintf
              "(not part of the golden) scenario6 (cc cleanup race): a=%s b=%s attempts=%d->%d \
               succeeded=%d\n\
               %!"
              (match r.res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match r.res_b with Ok () -> "ok" | Error m -> "err:" ^ m)
              attempts_after_fail attempts_after_commit succeeded_after_commit;
            p
              "scenario 6 (cc cleanup race): concurrent first-time finalizer waits behind failing \
               cleanup without running release hooks early"
              (r.a_entered && r.lock_held && r.b_reached && (not r.b_returned_early)
             && (not finalized_after_fail) && attempts_after_fail = 0
              && (match r.res_a with
                | Error msg -> String.equal msg "rh_cleanup_race domain A await failure"
                | Ok () -> false)
              &&
              match r.res_b with
              | Error msg -> String.equal msg "rh_cleanup_race domain B await failure"
              | Ok () -> false);
            p
              "scenario 6 (cc cleanup race): uninjected retry commits cleanup and runs release \
               hook once"
              (Result.is_ok res_commit && finalized_after_commit && attempts_after_commit = 1
             && succeeded_after_commit = 1)
          in

          let ac1 = AC.snapshot () in
          p "cc scenarios cleanly released all pools and contexts"
            (ac1.AC.live_working_pools = ac0.AC.live_working_pools
            && ac1.AC.contexts_created - ac1.AC.contexts_released
               = ac0.AC.contexts_created - ac0.AC.contexts_released));
    };

  (* Scenario 7 (multidev_cc through [Context.release]): exercises concurrent two-domain
     [Context.release] retries with [Context.add_release_hook], [Context.adopt_ancestor], and a live
     sibling upload fork. Verifies: (a) deterministic in-flight retry through [Context.release]:
     failing domain reports its hook exception, concurrent domain retries to success, adopted
     ancestor stays live and readable through the surviving fork until the fork itself is released,
     and [Context.add_release_hook] refuses a released context; (b) 100-trial concurrent two-domain
     [Context.release] stress race targeting [release_minted]'s [given_back] bookkeeping: the
     adopted ancestor is never released early while a sibling fork holds it, and releasing the
     sibling frees it exactly once in every trial. *)
  let () =
    let ctx_root = Context.cpu ~threads:2 () in
    p "scenario 7 runs through Context on multidev_cc"
      (String.equal (Context.backend_name ctx_root) "multidev_cc");
    let ac0 = AC.snapshot () in
    let anc_nd = make_nd "rh_ctx_anc_nd" in
    let leaf_nd = make_nd ~offset:10 "rh_ctx_leaf_nd" in

    (* 7a: deterministic in-flight concurrent [Context.release] with adopted ancestor + sibling. *)
    let tn_anc = make_node "rh_ctx_anc" in
    let tn1 = make_node "rh_ctx_leaf1" in
    let tn2 = make_node "rh_ctx_fork2" in
    let anc_base = Context.decide_readings ~skip_empty:false ctx_root ([], [], []) in
    let anc = Context.from_host anc_base tn_anc anc_nd in
    let child = Context.decide_readings ~skip_empty:false anc ([], [], []) in
    Context.adopt_ancestor child ~ancestor:anc;
    let leaf1 = Context.from_host child tn1 leaf_nd in
    let fork2 = Context.from_host child tn2 leaf_nd in
    let anc_released_count = Atomic.make 0 in
    Context.add_release_hook anc (fun () -> Atomic.incr anc_released_count);
    let attempts = Atomic.make 0 in
    let succeeded = Atomic.make 0 in
    let overlap = Atomic.make false in
    let hook =
      make_hook ~device_id:0 ~routine:"rh_ctx_release" ~key:"k_ctx" ~attempts ~succeeded
        ~overlap_detected:overlap ()
    in
    Context.add_release_hook leaf1 hook;
    let r =
      run_inflight_retry
        ~run_a:(fun ~on_enter ->
          FI.with_event_callback
            (fun ev ->
              if FI.equal_point ev.point FI.Graph_exec_before_destroy then (
                on_enter ();
                failwith "rh_ctx_release domain A failure"))
            ~f:(fun () -> catch_context_release leaf1))
        ~run_b:(fun ~signal_gate:_ ->
          FI.with_event_callback (fun _ -> ()) ~f:(fun () -> catch_context_release leaf1))
        ()
    in
    let attempts_after_pair = Atomic.get attempts in
    let succeeded_after_pair = Atomic.get succeeded in
    let anc_count_while_fork_live = Atomic.get anc_released_count in
    let fork2_reads_anc =
      match Context.get_values fork2 tn_anc with
      | [| a; b; c; d |] -> Float.(a = 1. && b = 2. && c = 3. && d = 4.)
      | _ -> false
      | exception _ -> false
    in
    let dead_hook_refused =
      match Context.add_release_hook leaf1 (fun () -> ()) with
      | () -> false
      | exception Utils.User_error _ -> true
    in
    let res_third = catch_context_release leaf1 in
    let attempts_after_third = Atomic.get attempts in
    let anc_count_after_third = Atomic.get anc_released_count in
    let res_fork2 = catch_context_release fork2 in
    let anc_count_after_fork2 = Atomic.get anc_released_count in
    let attempts_after_fork2 = Atomic.get attempts in
    Stdio.eprintf
      "(not part of the golden) scenario7a (Context.release): a=%s b=%s attempts=%d->%d->%d \
       succeeded=%d anc=%d->%d->%d\n\
       %!"
      (match r.res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
      (match r.res_b with Ok () -> "ok" | Error m -> "err:" ^ m)
      attempts_after_pair attempts_after_third attempts_after_fork2 succeeded_after_pair
      anc_count_while_fork_live anc_count_after_third anc_count_after_fork2;
    p
      "scenario 7a (Context.release): concurrent retry preserves hook failure, succeeds on retry, \
       and third release is a no-op"
      (r.a_entered && r.b_reached && (not r.b_returned_early)
      && (match r.res_a with
        | Error msg -> String.equal msg "rh_ctx_release domain A failure"
        | Ok () -> false)
      && Result.is_ok r.res_b && Result.is_ok res_third && attempts_after_pair = 2
      && succeeded_after_pair = 1
      && attempts_after_third = attempts_after_pair
      && (not (Atomic.get overlap))
      && dead_hook_refused);
    p
      "scenario 7a (Context.release): adopted ancestor stays live and readable until last holder \
       releases it"
      (anc_count_while_fork_live = 0 && anc_count_after_third = 0 && fork2_reads_anc
     && Result.is_ok res_fork2 && anc_count_after_fork2 = 1
      && attempts_after_fork2 = attempts_after_pair);

    (* 7b: 100-trial stress race targeting concurrent [Context.release] retirement +
       [release_minted] bookkeeping: Domain A fails the hook on initial release while Domain B
       enters [Context.release] in flight and immediately succeeds on retry, so both domains hit
       [release_minted] concurrently while sibling [fork2] still holds the adopted ancestor. *)
    let trials = 100 in
    let early_anc_releases = ref 0 in
    let bad_anc_final = ref 0 in
    let bad_hook_counts = ref 0 in
    let failed_reads = ref 0 in
    let barrier_timeouts = ref 0 in
    for i = 0 to trials - 1 do
      let tn_a = make_node ("rh_ctx_s_anc_" ^ Int.to_string i) in
      let tn_l1 = make_node ("rh_ctx_s_l1_" ^ Int.to_string i) in
      let tn_f2 = make_node ("rh_ctx_s_f2_" ^ Int.to_string i) in
      let anc_b = Context.decide_readings ~skip_empty:false ctx_root ([], [], []) in
      let anc_i = Context.from_host anc_b tn_a anc_nd in
      let child_i = Context.decide_readings ~skip_empty:false anc_i ([], [], []) in
      Context.adopt_ancestor child_i ~ancestor:anc_i;
      let l1 = Context.from_host child_i tn_l1 leaf_nd in
      let f2 = Context.from_host child_i tn_f2 leaf_nd in
      let anc_cnt = Atomic.make 0 in
      Context.add_release_hook anc_i (fun () -> Atomic.incr anc_cnt);
      let h_attempts = Atomic.make 0 in
      let h_succeeded = Atomic.make 0 in
      let h_overlap = Atomic.make false in
      Context.add_release_hook l1
        (make_hook ~device_id:0 ~routine:"rh_ctx_stress" ~key:(Int.to_string i) ~attempts:h_attempts
           ~succeeded:h_succeeded ~overlap_detected:h_overlap ());
      let a_gate = make_gate () in
      let barrier = make_barrier () in
      let dom_b =
        Stdlib.Domain.spawn (fun () ->
            let entered = await_entered ~seconds:5.0 a_gate in
            let b_ok = barrier () in
            let res =
              FI.with_event_callback (fun _ -> ()) ~f:(fun () -> catch_context_release l1)
            in
            (entered, b_ok, res))
      in
      let a_ok = ref false in
      let res_a =
        Exn.protect
          ~finally:(fun () -> mark_exited a_gate)
          ~f:(fun () ->
            FI.with_event_callback
              (fun ev ->
                if FI.equal_point ev.point FI.Graph_exec_before_destroy then (
                  mark_entered a_gate;
                  a_ok := barrier ();
                  failwith "rh_ctx_stress A"))
              ~f:(fun () -> catch_context_release l1))
      in
      let entered, b_ok, res_b = Stdlib.Domain.join dom_b in
      if not (entered && !a_ok && b_ok) then Int.incr barrier_timeouts;
      if Atomic.get anc_cnt <> 0 then Int.incr early_anc_releases;
      (match Context.get_values f2 tn_a with
      | [| a; b; c; d |] when Float.(a = 1. && b = 2. && c = 3. && d = 4.) -> ()
      | _ -> Int.incr failed_reads
      | exception _ -> Int.incr failed_reads);
      if
        (match res_a with Error msg -> not (String.equal msg "rh_ctx_stress A") | Ok () -> true)
        || (not (Result.is_ok res_b))
        || Atomic.get h_attempts <> 2
        || Atomic.get h_succeeded <> 1
        || Atomic.get h_overlap
      then Int.incr bad_hook_counts;
      Context.release f2;
      if Atomic.get anc_cnt <> 1 then Int.incr bad_anc_final
    done;
    let ac1 = AC.snapshot () in
    Stdio.eprintf
      "(not part of the golden) scenario7b (%d trials): early_anc=%d bad_anc_final=%d bad_hooks=%d \
       failed_reads=%d barrier_timeouts=%d\n\
       %!"
      trials !early_anc_releases !bad_anc_final !bad_hook_counts !failed_reads !barrier_timeouts;
    p
      "scenario 7b (Context.release stress): adopted ancestor never released early across 100 \
       concurrent retries"
      (!barrier_timeouts = 0 && !early_anc_releases = 0 && !failed_reads = 0 && !bad_anc_final = 0
     && !bad_hook_counts = 0);
    p "scenario 7 (Context.release): all working pools cleanly freed"
      (ac1.AC.live_working_pools = ac0.AC.live_working_pools)
  in

  (* Scenario 8 (cc through [Context.release]): concurrent failing [Context.release] cleanups must
     never set [finalized] provisionally during [cleanup ()], so neither domain retires the
     still-live context's ledger/written records or releases its adopted ancestor while another
     domain's retry cleanup is in progress and subsequently fails. *)
  let () =
    let cc_root = Context.cpu () in
    let ac0 = AC.snapshot () in
    let anc_nd = make_nd "rh_s8_anc_nd" in
    let leaf_nd = make_nd ~offset:20 "rh_s8_leaf_nd" in

    (* 8a: deterministic in-flight failing cleanups on the same [Context.t]. *)
    let tn_anc = make_node "rh_s8_anc" in
    let tn_leaf = make_node "rh_s8_leaf" in
    let anc =
      Context.from_host
        (Context.decide_readings ~skip_empty:false cc_root ([], [], []))
        tn_anc anc_nd
    in
    let child = Context.decide_readings ~skip_empty:false anc ([], [], []) in
    Context.adopt_ancestor child ~ancestor:anc;
    let leaf = Context.from_host child tn_leaf leaf_nd in
    let anc_released = Atomic.make 0 in
    let leaf_hook_attempts = Atomic.make 0 in
    Context.add_release_hook anc (fun () -> Atomic.incr anc_released);
    Context.add_release_hook leaf (fun () -> Atomic.incr leaf_hook_attempts);
    let r =
      run_inflight_retry
        ~early_predicate:(fun () ->
          Atomic.get anc_released > 0 || Atomic.get leaf_hook_attempts > 0)
        ~run_a:(fun ~on_enter ->
          FI.with_event_callback
            (fun ev ->
              if FI.equal_point ev.point FI.Finalize_before_await then (
                on_enter ();
                failwith "rh_s8 domain A await failure"))
            ~f:(fun () -> catch_context_release leaf))
        ~run_b:(fun ~signal_gate:_ ->
          FI.with_event_callback
            (fun ev ->
              if FI.equal_point ev.point FI.Finalize_before_await then
                failwith "rh_s8 domain B await failure")
            ~f:(fun () -> catch_context_release leaf))
        ()
    in
    let anc_after_fail = Atomic.get anc_released in
    let leaf_hook_after_fail = Atomic.get leaf_hook_attempts in
    let leaf_still_written = Context.buffer_written leaf tn_leaf in
    let anc_still_written = Context.buffer_written leaf tn_anc in
    let leaf_readable =
      match (Context.get_values leaf tn_anc, Context.get_values leaf tn_leaf) with
      | [| 1.; 2.; 3.; 4. |], [| 21.; 22.; 23.; 24. |] -> true
      | _ -> false
      | exception _ -> false
    in
    let res_commit = catch_context_release leaf in
    let anc_after_commit = Atomic.get anc_released in
    let leaf_hook_after_commit = Atomic.get leaf_hook_attempts in
    let written_after_commit = Context.buffer_written leaf tn_leaf in

    (* 8b: 50-trial barrier stress loop catching the window where Domain A exits a failed cleanup
       while Domain B is inside its own failing retry cleanup. *)
    let trials = 50 in
    let premature_retire = ref 0 in
    let bad_commit = ref 0 in
    let barrier_timeouts = ref 0 in
    for i = 0 to trials - 1 do
      let tn_a = make_node ("rh_s8s_anc_" ^ Int.to_string i) in
      let tn_l = make_node ("rh_s8s_leaf_" ^ Int.to_string i) in
      let anc_i =
        Context.from_host
          (Context.decide_readings ~skip_empty:false cc_root ([], [], []))
          tn_a anc_nd
      in
      let child_i = Context.decide_readings ~skip_empty:false anc_i ([], [], []) in
      Context.adopt_ancestor child_i ~ancestor:anc_i;
      let leaf_i = Context.from_host child_i tn_l leaf_nd in
      let anc_cnt = Atomic.make 0 in
      let leaf_cnt = Atomic.make 0 in
      Context.add_release_hook anc_i (fun () -> Atomic.incr anc_cnt);
      Context.add_release_hook leaf_i (fun () -> Atomic.incr leaf_cnt);
      let barrier = make_barrier () in
      let dom_b =
        Stdlib.Domain.spawn (fun () ->
            let b_ok = barrier () in
            let res =
              FI.with_event_callback
                (fun ev ->
                  if FI.equal_point ev.point FI.Finalize_before_await then (
                    for _ = 1 to 200 do
                      Stdlib.Domain.cpu_relax ()
                    done;
                    failwith "rh_s8s B"))
                ~f:(fun () -> catch_context_release leaf_i)
            in
            (b_ok, res))
      in
      let a_ok = barrier () in
      let res_a =
        FI.with_event_callback
          (fun ev -> if FI.equal_point ev.point FI.Finalize_before_await then failwith "rh_s8s A")
          ~f:(fun () -> catch_context_release leaf_i)
      in
      let b_ok, res_b = Stdlib.Domain.join dom_b in
      if not (a_ok && b_ok) then Int.incr barrier_timeouts;
      let still_ok =
        Result.is_error res_a && Result.is_error res_b
        && Atomic.get anc_cnt = 0
        && Atomic.get leaf_cnt = 0
        && Context.buffer_written leaf_i tn_l
        &&
        match Context.get_values leaf_i tn_a with
        | [| 1.; 2.; 3.; 4. |] -> true
        | _ -> false
        | exception _ -> false
      in
      if not still_ok then Int.incr premature_retire;
      Context.release leaf_i;
      if Atomic.get anc_cnt <> 1 || Atomic.get leaf_cnt <> 1 || Context.buffer_written leaf_i tn_l
      then Int.incr bad_commit
    done;
    let ac1 = AC.snapshot () in
    Stdio.eprintf
      "(not part of the golden) scenario8 (cc Context.release cleanup retry): a=%s b=%s anc=%d->%d \
       leaf_hook=%d->%d stress_premature=%d bad_commit=%d barrier_timeouts=%d\n\
       %!"
      (match r.res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
      (match r.res_b with Ok () -> "ok" | Error m -> "err:" ^ m)
      anc_after_fail anc_after_commit leaf_hook_after_fail leaf_hook_after_commit !premature_retire
      !bad_commit !barrier_timeouts;
    p
      "scenario 8a (Context.release cleanup retry): failing concurrent cleanups leave ancestor and \
       ledger live until commit"
      (r.a_entered && r.b_reached && (not r.b_returned_early)
      && (match r.res_a with
        | Error msg -> String.equal msg "rh_s8 domain A await failure"
        | Ok () -> false)
      && (match r.res_b with
        | Error msg -> String.equal msg "rh_s8 domain B await failure"
        | Ok () -> false)
      && anc_after_fail = 0 && leaf_hook_after_fail = 0 && leaf_still_written && anc_still_written
      && leaf_readable && Result.is_ok res_commit && anc_after_commit = 1
      && leaf_hook_after_commit = 1 && not written_after_commit);
    p
      "scenario 8b (Context.release cleanup stress): zero premature retirements across 50 \
       concurrent failing retries"
      (!barrier_timeouts = 0 && !premature_retire = 0 && !bad_commit = 0
      && ac1.AC.live_working_pools = ac0.AC.live_working_pools)
  in

  (* Scenario 9 (multidev_cc through [Context.release]): [Context.add_release_hook] racing final
     [Context.release] must either enqueue before [run_release_hooks] drains (so the hook runs) or
     fail with [Utils.User_error] (dead handle) without stranding an unrun hook. *)
  let () =
    let ctx_root = Context.cpu ~threads:2 () in
    let ac0 = AC.snapshot () in
    let nd = make_nd ~offset:30 "rh_s9_nd" in

    (* 9a: deterministic race while Domain A is inside an initial release hook holding [hooks_mutex]
       with [finalized = true]. Domain B's [add_release_hook] must wait on [hooks_mutex] and then
       refuse with [User_error], leaving [late_ran = 0]. *)
    let tn0 = make_node "rh_s9_a" in
    let leaf0 =
      Context.from_host (Context.decide_readings ~skip_empty:false ctx_root ([], [], [])) tn0 nd
    in
    let late_ran = Atomic.make 0 in
    let h0_attempts = Atomic.make 0 in
    let h0_succeeded = Atomic.make 0 in
    let h0_overlap = Atomic.make false in
    Context.add_release_hook leaf0
      (make_hook ~device_id:0 ~routine:"rh_s9_det" ~key:"h0" ~attempts:h0_attempts
         ~succeeded:h0_succeeded ~overlap_detected:h0_overlap ());
    let reg_dead_error = Atomic.make false in
    let r =
      run_inflight_retry
        ~run_a:(fun ~on_enter ->
          FI.with_event_callback
            (fun ev -> if FI.equal_point ev.point FI.Graph_exec_before_destroy then on_enter ())
            ~f:(fun () -> catch_context_release leaf0))
        ~run_b:(fun ~signal_gate:_ ->
          match Context.add_release_hook leaf0 (fun () -> Atomic.incr late_ran) with
          | () -> Ok ()
          | exception Utils.User_error _ ->
              Atomic.set reg_dead_error true;
              Error "dead_handle")
        ()
    in

    (* 9b: 100-trial barrier stress race between [Context.release] and [Context.add_release_hook].
       Every trial must land in exactly one of the two atomic outcomes: registered-and-ran or
       dead-handle-and-not-ran (zero stranded hooks). *)
    let trials = 100 in
    let registered_and_ran = ref 0 in
    let dead_and_not_ran = ref 0 in
    let stranded = ref 0 in
    let ran_after_dead_error = ref 0 in
    let barrier_timeouts = ref 0 in
    for i = 0 to trials - 1 do
      let tn_i = make_node ("rh_s9s_" ^ Int.to_string i) in
      let leaf_i =
        Context.from_host (Context.decide_readings ~skip_empty:false ctx_root ([], [], [])) tn_i nd
      in
      let raced_ran = Atomic.make 0 in
      let barrier = make_barrier () in
      let dom_b =
        Stdlib.Domain.spawn (fun () ->
            let b_ok = barrier () in
            for _ = 1 to Int.rem i 5 * 500 do
              Stdlib.Domain.cpu_relax ()
            done;
            let reg_outcome =
              match Context.add_release_hook leaf_i (fun () -> Atomic.incr raced_ran) with
              | () -> `Registered
              | exception Utils.User_error _ -> `Dead_handle
            in
            (b_ok, reg_outcome))
      in
      let a_ok = barrier () in
      Context.release leaf_i;
      let b_ok, reg_outcome = Stdlib.Domain.join dom_b in
      if not (a_ok && b_ok) then Int.incr barrier_timeouts;
      let ran = Atomic.get raced_ran in
      match (reg_outcome, ran) with
      | `Registered, 1 -> Int.incr registered_and_ran
      | `Dead_handle, 0 -> Int.incr dead_and_not_ran
      | `Registered, _ -> Int.incr stranded
      | `Dead_handle, _ -> Int.incr ran_after_dead_error
    done;
    let ac1 = AC.snapshot () in
    Stdio.eprintf
      "(not part of the golden) scenario9 (add_release_hook race): det_b=%s late_ran=%d \
       stress(%d): reg_and_ran=%d dead_and_not_ran=%d stranded=%d ran_after_dead=%d \
       barrier_timeouts=%d\n\
       %!"
      (match r.res_b with Ok () -> "ok" | Error m -> "err:" ^ m)
      (Atomic.get late_ran) trials !registered_and_ran !dead_and_not_ran !stranded
      !ran_after_dead_error !barrier_timeouts;
    p
      "scenario 9a (add_release_hook race): registration during in-flight final release waits and \
       reports dead handle without stranding hook"
      (r.a_entered && r.b_reached && (not r.b_returned_early) && Result.is_ok r.res_a
     && Atomic.get reg_dead_error
      && Atomic.get late_ran = 0
      && Atomic.get h0_attempts = 1
      && Atomic.get h0_succeeded = 1);
    p
      "scenario 9b (add_release_hook stress): every racing registration either runs its hook or \
       reports dead handle (zero stranded hooks)"
      (!barrier_timeouts = 0 && !stranded = 0 && !ran_after_dead_error = 0
      && !registered_and_ran + !dead_and_not_ran = trials
      && ac1.AC.live_working_pools = ac0.AC.live_working_pools)
  in

  (* Scenario 10 (cc through [Context.release]): while Domain A is paused at [Finalize_before_free]
     (after [Backend.await], actively tearing down pools), Domain B starts buffer operations
     ([Context.get_values] on both the handle and a descendant). [check_live] must refuse them via
     [finalizing || finalized] before they ever reach the backend ([To_host_before_copy] hits = 0),
     and if cleanup raises, [finalizing] clears so the still-live handle remains readable until a
     subsequent [Context.release] commits. *)
  let () =
    let cc_root = Context.cpu () in
    let ac0 = AC.snapshot () in
    let tn_leaf = make_node "rh_s10_leaf" in
    let leaf_nd = make_nd ~offset:40 "rh_s10_nd" in
    let leaf =
      Context.from_host
        (Context.decide_readings ~skip_empty:false cc_root ([], [], []))
        tn_leaf leaf_nd
    in
    let desc = Context.decide_readings ~skip_empty:false leaf ([], [], []) in
    let a_gate = make_gate () in
    let b_done = Atomic.make false in
    let to_host_hits = Atomic.make 0 in
    let dom_b =
      Stdlib.Domain.spawn (fun () ->
          let entered = await_entered ~seconds:5.0 a_gate in
          Exn.protect
            ~finally:(fun () -> Atomic.set b_done true)
            ~f:(fun () ->
              if not entered then (false, false, false)
              else
                FI.with_event_callback
                  (fun ev ->
                    if FI.equal_point ev.point FI.To_host_before_copy then Atomic.incr to_host_hits)
                  ~f:(fun () ->
                    let leaf_refused =
                      match Context.get_values leaf tn_leaf with
                      | _ -> false
                      | exception Utils.User_error _ -> true
                    in
                    let desc_refused =
                      match Context.get_values desc tn_leaf with
                      | _ -> false
                      | exception Utils.User_error _ -> true
                    in
                    (true, leaf_refused, desc_refused))))
    in
    let b_finished_during_pause = ref false in
    let res_a =
      Exn.protect
        ~finally:(fun () -> mark_exited a_gate)
        ~f:(fun () ->
          FI.with_event_callback
            (fun ev ->
              if FI.equal_point ev.point FI.Finalize_before_free then (
                mark_entered a_gate;
                b_finished_during_pause := await_flag ~seconds:5.0 b_done;
                failwith "rh_s10 abort free"))
            ~f:(fun () -> catch_context_release leaf))
    in
    let a_entered, leaf_refused, desc_refused = Stdlib.Domain.join dom_b in
    let backend_hits = Atomic.get to_host_hits in
    let readable_after_failed_free =
      match Context.get_values leaf tn_leaf with
      | [| 41.; 42.; 43.; 44. |] -> true
      | _ -> false
      | exception _ -> false
    in
    Context.release desc;
    Context.release leaf;
    let refused_after_commit =
      match Context.get_values leaf tn_leaf with _ -> false | exception Utils.User_error _ -> true
    in
    let ac1 = AC.snapshot () in
    Stdio.eprintf
      "(not part of the golden) scenario10 (teardown check_live): a=%s backend_hits=%d\n%!"
      (match res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
      backend_hits;
    p
      "scenario 10 (teardown check_live): buffer ops on handle and descendant are refused during \
       Finalize_before_free before reaching backend"
      (a_entered && !b_finished_during_pause && leaf_refused && desc_refused && backend_hits = 0
      && match res_a with Error msg -> String.equal msg "rh_s10 abort free" | Ok () -> false);
    p
      "scenario 10 (teardown check_live): failed cleanup clears finalizing for retry and committed \
       release refuses later reads"
      (readable_after_failed_free && refused_after_commit
      && ac1.AC.live_working_pools = ac0.AC.live_working_pools)
  in

  (* Scenario 11 (gh-ocannl-2571, CUDA/HIP): multi-domain upload-fork [destroy_graphs] retry under
     [Resource_fault_injection]. Uses the ambient backend via [Context.auto] and gates on CUDA/HIP
     with graph capture enabled. *)
  let () =
    let ctx0 = Context.auto () in
    let backend = Context.backend_name ctx0 in
    let on_cuda = String.equal backend "cuda" in
    let on_hip = String.equal backend "hip" in
    let on_cuda_or_hip = on_cuda || on_hip in
    let capture_on =
      lazy
        (Utils.get_global_flag ~default:true ~arg_name:"gpu_graph_capture"
        && not (Utils.debug_log_from_routines ()))
    in
    let gpu_graph_leg =
      Verdict.sub_leg
        (Verdict.leg ~when_:on_cuda_or_hip ~on:backend ())
        ~when_:capture_on ~aggregation:`Environment
        ~on:"graph capture off (gpu_graph_capture=false or routine logging)"
    in
    let gpu_ir =
      lazy
        (let idx_sym, bindings = Idx.get_static_symbol ~static_range:4 Idx.Empty in
         let b_mid = (Ll_test.node_factory ~first_id:257100 ~dims:[| 8 |] ()) "rh_gpu_mid"
         and b_out = (Ll_test.node_factory ~first_id:257110 ~dims:[| 8 |] ()) "rh_gpu_out" in
         Ll_test.materialize b_mid;
         Ll_test.materialize b_out;
         let i = Ll_test.sym () and j = Ll_test.sym () in
         let llc =
           Ll_test.seq
             (Ll_test.loop_n i 8
                (Ll_test.set b_mid
                   [| Ll_test.iter i |]
                   (Ll_test.add (Ll_test.tick i) (Ll_test.tick idx_sym.static_symbol))))
             (Ll_test.loop_n j 8
                (Ll_test.set b_out
                   [| Ll_test.iter j |]
                   (Ll_test.add (Ll_test.get b_mid [| Ll_test.iter j |]) (Ll_test.c 10.))))
         in
         let pre =
           Ll_test.optimize ~materialized:[ b_mid; b_out ] ~static_indices:[ idx_sym ]
             ~name:"rh_gpu_two_execs" llc
         in
         (idx_sym, bindings, b_out, pre))
    in
    let expected_b_out idx_val = Array.init 8 ~f:(fun j -> Float.of_int (12 + j + idx_val)) in
    let compile_gpu_routine ~name =
      let idx_sym, bindings, b_out, pre = Lazy.force gpu_ir in
      let ctx, routine =
        Context.link
          (Context.compile_lowered
             ~lowered_transform:(two_segments ~static_indices:[ idx_sym ])
             ctx0
             (Context.lowering_as_written ~name ~bindings pre))
      in
      (idx_sym, b_out, ctx, routine)
    in
    let run_at ctx routine idx_sym idx_val =
      Idx.find_exn routine.Context.bindings idx_sym := idx_val;
      Context.run ctx routine
    in
    (* No run of the routine writes it ([expected_b_out] is at least 12): a value check after a run
       that follows [overwrite] reads that run's own launch, not an earlier run's output left in the
       buffer the upload forks share. *)
    let sentinel = Array.create ~len:8 (-7.) in
    let overwrite ctx b_out =
      let ctx = Context.set_values ctx b_out sentinel in
      (ctx, Array.equal Float.equal (Context.get_values ctx b_out) sentinel)
    in

    (* 11a: deterministic in-flight partial [destroy_graphs] failure across two cached graph execs
       on upload forks [f1] and [f2]. While Domain A pauses inside [destroy_graphs] holding
       [hooks_mutex], Domain B acquires [graph_cache.lock] via [live_graph_execs] (proving
       [graph_cache.lock] is free while [destroy_graphs] is paused under [hooks_mutex]), reads both
       shared routine output and its own host upload on [f2], probes [hooks_mutex] directly via
       [Context.add_release_hook f1], enters [Context.release f2] through [Finalize_before_free],
       blocks on [hooks_mutex], and retries ONLY the failed exec key cleanly once Domain A restores
       it. *)
    in_leg ~leg:gpu_graph_leg
      "scenario 11a (gpu upload-fork destroy_graphs): graph_cache.lock is free while \
       destroy_graphs is paused under hooks_mutex and sibling retries exact failed key"
      (fun label ->
        let live0 = count ctx0 "live_graph_execs" in
        let created0 = count ctx0 "graph_execs_created" in
        let destroyed0 = count ctx0 "graph_execs_destroyed" in
        let ac0 = AC.snapshot () in
        let routine_name = "rh_gpu_11a" in
        let idx_sym, b_out, compiled, routine = compile_gpu_routine ~name:routine_name in
        let compiled = run_at compiled routine idx_sym 0 in
        let compiled = run_at compiled routine idx_sym 1 in
        Context.sync compiled;
        let live_cached = count ctx0 "live_graph_execs" in
        let created_cached = count ctx0 "graph_execs_created" in
        let compiled_vals = Context.get_values compiled b_out in
        let tn_u1 = make_node "rh_gpu_11a_u1" in
        let tn_u2 = make_node "rh_gpu_11a_u2" in
        let nd1 = make_nd ~offset:50 "rh_gpu_11a_nd1" in
        let nd2 = make_nd ~offset:60 "rh_gpu_11a_nd2" in
        let f1 = Context.from_host compiled tn_u1 nd1 in
        let f2 = Context.from_host compiled tn_u2 nd2 in
        let distinct_units = not (Context.same_release_unit f1 f2) in
        let f1_reads_u1 =
          match Context.get_values f1 tn_u1 with [| 51.; 52.; 53.; 54. |] -> true | _ -> false
        in
        let destroy_keys_a = ref [] in
        let failed_key = ref None in
        let retry_keys_b = ref [] in
        let live_mid = ref (-1) in
        let f2_mid_b_out = ref [||] in
        let f2_mid_u2 = ref [||] in
        let probe_returned = Atomic.make false in
        let probe_dead_error = Atomic.make false in
        let late_hook_ran = Atomic.make 0 in
        let r =
          run_inflight_retry ~signal_b_inside_run_b:true
            ~early_predicate:(fun () -> Atomic.get probe_returned)
            ~run_a:(fun ~on_enter ->
              FI.with_event_callback
                (fun ev ->
                  match (ev.point, ev.artifact) with
                  | FI.Graph_exec_before_destroy, FI.Graph_capture { routine = r; key = Some k; _ }
                    when String.equal r routine_name ->
                      destroy_keys_a := k :: !destroy_keys_a;
                      if List.length !destroy_keys_a = 1 then (
                        failed_key := Some k;
                        on_enter ();
                        failwith "rh_gpu_11a domain A destroy failure")
                  | _ -> ())
                ~f:(fun () -> catch_context_release f1))
            ~run_b:(fun ~signal_gate ->
              live_mid := count ctx0 "live_graph_execs";
              f2_mid_b_out := Context.get_values f2 b_out;
              f2_mid_u2 := Context.get_values f2 tn_u2;
              (* Probe [hooks_mutex] directly via [Context.add_release_hook f1], which acquires
                 [hooks_mutex] with no intervening pool cleanup: if Domain A ran [destroy_graphs]
                 without holding [hooks_mutex], this probe sees [f1.finalized = true], returns
                 [User_error] immediately, and trips [early_predicate] regardless of how long [f2]'s
                 pool frees take. *)
              let probe_ready = Atomic.make false in
              let dom_probe =
                Stdlib.Domain.spawn (fun () ->
                    Atomic.set probe_ready true;
                    Exn.protect
                      ~finally:(fun () -> Atomic.set probe_returned true)
                      ~f:(fun () ->
                        match Context.add_release_hook f1 (fun () -> Atomic.incr late_hook_ran) with
                        | () -> ()
                        | exception Utils.User_error _ -> Atomic.set probe_dead_error true))
              in
              Exn.protect
                ~finally:(fun () -> Stdlib.Domain.join dom_probe)
                ~f:(fun () ->
                  ignore (await_flag ~seconds:5.0 probe_ready : bool);
                  FI.with_event_callback
                    (fun ev ->
                      match (ev.point, ev.artifact) with
                      | FI.Finalize_before_free, _ -> signal_gate ()
                      | ( FI.Graph_exec_before_destroy,
                          FI.Graph_capture { routine = r; key = Some k; _ } )
                        when String.equal r routine_name ->
                          retry_keys_b := k :: !retry_keys_b
                      | _ -> ())
                    ~f:(fun () -> catch_context_release f2)))
            ()
        in
        let live_after_pair = count ctx0 "live_graph_execs" in
        let destroyed_after_pair = count ctx0 "graph_execs_destroyed" in
        let third_hits = ref 0 in
        let res_third_f1, res_third_f2 =
          FI.with_callback
            (function FI.Graph_exec_before_destroy -> Int.incr third_hits | _ -> ())
            ~f:(fun () -> (catch_context_release f1, catch_context_release f2))
        in
        let destroyed_after_third = count ctx0 "graph_execs_destroyed" in
        let ac1 = AC.snapshot () in
        let distinct_keys_a =
          match !destroy_keys_a with [ k2; k1 ] -> not (String.equal k1 k2) | _ -> false
        in
        let retried_exact_failed_key =
          match (!failed_key, !retry_keys_b) with
          | Some fk, [ rk ] -> String.equal fk rk
          | _ -> false
        in
        let f2_mid_u2_ok = match !f2_mid_u2 with [| 61.; 62.; 63.; 64. |] -> true | _ -> false in
        Stdio.eprintf
          "(not part of the golden) scenario11a (%s): live=%d->%d->%d->%d created_delta=%d \
           destroyed_delta=%d->%d keys_a=%d retry_b=%d third_hits=%d b_early=%b probe_dead=%b \
           late_hook=%d a=%s b=%s\n\
           %!"
          backend live0 live_cached !live_mid live_after_pair (created_cached - created0)
          (destroyed_after_pair - destroyed0)
          (destroyed_after_third - destroyed0)
          (List.length !destroy_keys_a) (List.length !retry_keys_b) !third_hits r.b_returned_early
          (Atomic.get probe_dead_error) (Atomic.get late_hook_ran)
          (match r.res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
          (match r.res_b with Ok () -> "ok" | Error m -> "err:" ^ m);
        p label
          (live_cached = live0 + 2
          && created_cached = created0 + 2
          && distinct_units && f1_reads_u1 && r.a_entered && r.b_reached && (not r.b_returned_early)
          && Atomic.get probe_dead_error
          && Atomic.get late_hook_ran = 0
          && !live_mid = live0 && f2_mid_u2_ok
          && (match r.res_a with
            | Error msg -> String.equal msg "rh_gpu_11a domain A destroy failure"
            | Ok () -> false)
          && Result.is_ok r.res_b && Result.is_ok res_third_f1 && Result.is_ok res_third_f2
          && distinct_keys_a && retried_exact_failed_key && live_after_pair = live0
          && destroyed_after_pair = destroyed0 + 2
          && destroyed_after_third = destroyed0 + 2
          && !third_hits = 0
          && ac1.AC.live_working_pools = ac0.AC.live_working_pools
          && ac1.AC.live_constant_pools = ac0.AC.live_constant_pools
          && Verdict.within ~what_ran:"compiled" label compiled_vals (expected_b_out 1) ~tol
          && Verdict.within ~what_ran:"f2_mid" label !f2_mid_b_out (expected_b_out 1) ~tol));

    (* 11b: 20-trial barrier stress race where both domains concurrently release unfinalized upload
       forks and both fail [Graph_exec_before_destroy]. Both domains must report their exact
       injected error (proving both reached the seam), the cached graph exec must stay preserved for
       an uninjected retry, and retry must destroy it exactly once with zero pool leaks. *)
    in_leg ~leg:gpu_graph_leg
      "scenario 11b (gpu upload-fork destroy_graphs stress): zero dropped hooks, silent oks, or \
       leaked graph execs across 20 concurrent failing fork releases" (fun label ->
        let trials = 20 in
        let live0 = count ctx0 "live_graph_execs" in
        let created0 = count ctx0 "graph_execs_created" in
        let destroyed0 = count ctx0 "graph_execs_destroyed" in
        let ac0 = AC.snapshot () in
        let nd1 = make_nd ~offset:70 "rh_gpu_11b_nd1" in
        let nd2 = make_nd ~offset:80 "rh_gpu_11b_nd2" in
        let barrier_timeouts = ref 0 in
        let bad_domain_errors = ref 0 in
        let bad_after_fail = ref 0 in
        let bad_after_retry = ref 0 in
        let extra_noop_hits = ref 0 in
        for i = 0 to trials - 1 do
          let live_before = count ctx0 "live_graph_execs" in
          let destroyed_before = count ctx0 "graph_execs_destroyed" in
          let routine_name = "rh_gpu_11b_" ^ Int.to_string i in
          let idx_sym, _b_out, compiled, routine = compile_gpu_routine ~name:routine_name in
          let compiled = run_at compiled routine idx_sym (Int.rem i 4) in
          Context.sync compiled;
          let tn1 = make_node ("rh_gpu_11b_u1_" ^ Int.to_string i) in
          let tn2 = make_node ("rh_gpu_11b_u2_" ^ Int.to_string i) in
          let f1 = Context.from_host compiled tn1 nd1 in
          let f2 = Context.from_host compiled tn2 nd2 in
          let barrier = make_barrier () in
          let tag_a = "rh_gpu_11b A " ^ Int.to_string i in
          let tag_b = "rh_gpu_11b B " ^ Int.to_string i in
          let spin_fail tag (ev : FI.event) =
            match (ev.point, ev.artifact) with
            | FI.Graph_exec_before_destroy, FI.Graph_capture { routine = r; _ }
              when String.equal r routine_name ->
                for _ = 1 to 200 do
                  Stdlib.Domain.cpu_relax ()
                done;
                failwith tag
            | _ -> ()
          in
          let dom_b =
            Stdlib.Domain.spawn (fun () ->
                let b_ok = barrier () in
                let res =
                  FI.with_event_callback (spin_fail tag_b) ~f:(fun () -> catch_context_release f2)
                in
                (b_ok, res))
          in
          let a_ok = barrier () in
          let res_a =
            FI.with_event_callback (spin_fail tag_a) ~f:(fun () -> catch_context_release f1)
          in
          let b_ok, res_b = Stdlib.Domain.join dom_b in
          if not (a_ok && b_ok) then Int.incr barrier_timeouts;
          let both_hit_injected =
            (match res_a with Error msg -> String.equal msg tag_a | Ok () -> false)
            && match res_b with Error msg -> String.equal msg tag_b | Ok () -> false
          in
          if not both_hit_injected then Int.incr bad_domain_errors;
          if
            count ctx0 "live_graph_execs" <> live_before + 1
            || count ctx0 "graph_execs_destroyed" <> destroyed_before
          then Int.incr bad_after_fail;
          let res_retry = catch_context_release f1 in
          if
            (not (Result.is_ok res_retry))
            || count ctx0 "live_graph_execs" <> live_before
            || count ctx0 "graph_execs_destroyed" <> destroyed_before + 1
          then Int.incr bad_after_retry;
          let noop_hits = ref 0 in
          let res_noop =
            FI.with_callback
              (function FI.Graph_exec_before_destroy -> Int.incr noop_hits | _ -> ())
              ~f:(fun () -> catch_context_release f2)
          in
          if (not (Result.is_ok res_noop)) || !noop_hits <> 0 then Int.incr extra_noop_hits
        done;
        let live1 = count ctx0 "live_graph_execs" in
        let created1 = count ctx0 "graph_execs_created" in
        let destroyed1 = count ctx0 "graph_execs_destroyed" in
        let ac1 = AC.snapshot () in
        Stdio.eprintf
          "(not part of the golden) scenario11b (%s, %d trials): created_delta=%d \
           destroyed_delta=%d bad_domain_errors=%d bad_fail=%d bad_retry=%d extra_noop=%d \
           barrier_timeouts=%d\n\
           %!"
          backend trials (created1 - created0) (destroyed1 - destroyed0) !bad_domain_errors
          !bad_after_fail !bad_after_retry !extra_noop_hits !barrier_timeouts;
        p label
          (!barrier_timeouts = 0 && !bad_domain_errors = 0 && !bad_after_fail = 0
         && !bad_after_retry = 0 && !extra_noop_hits = 0 && live1 = live0
          && created1 = created0 + trials
          && destroyed1 = destroyed0 + trials
          && ac1.AC.live_working_pools = ac0.AC.live_working_pools
          && ac1.AC.live_constant_pools = ac0.AC.live_constant_pools));

    (* 11c: uninjected concurrent two-domain upload-fork control verifying both cached graph execs
       are destroyed exactly once across the racing pair with zero double-destroy or pool leak. *)
    in_leg ~leg:gpu_graph_leg
      "scenario 11c (gpu upload-fork control): uninjected concurrent fork releases destroy each \
       cached graph exec exactly once with no pool leak" (fun label ->
        let live0 = count ctx0 "live_graph_execs" in
        let created0 = count ctx0 "graph_execs_created" in
        let destroyed0 = count ctx0 "graph_execs_destroyed" in
        let ac0 = AC.snapshot () in
        let routine_name = "rh_gpu_11c" in
        let idx_sym, b_out, compiled, routine = compile_gpu_routine ~name:routine_name in
        let compiled = run_at compiled routine idx_sym 0 in
        let compiled = run_at compiled routine idx_sym 1 in
        Context.sync compiled;
        let live_cached = count ctx0 "live_graph_execs" in
        let created_cached = count ctx0 "graph_execs_created" in
        let got = Context.get_values compiled b_out in
        let tn_u1 = make_node "rh_gpu_11c_u1" in
        let tn_u2 = make_node "rh_gpu_11c_u2" in
        let nd1 = make_nd ~offset:90 "rh_gpu_11c_nd1" in
        let nd2 = make_nd ~offset:100 "rh_gpu_11c_nd2" in
        let f1 = Context.from_host compiled tn_u1 nd1 in
        let f2 = Context.from_host compiled tn_u2 nd2 in
        let total_hits = Atomic.make 0 in
        let count_hits (ev : FI.event) =
          match (ev.point, ev.artifact) with
          | FI.Graph_exec_before_destroy, FI.Graph_capture { routine = r; _ }
            when String.equal r routine_name ->
              Atomic.incr total_hits
          | _ -> ()
        in
        let barrier = make_barrier () in
        let dom_b =
          Stdlib.Domain.spawn (fun () ->
              let b_ok = barrier () in
              let res = FI.with_event_callback count_hits ~f:(fun () -> catch_context_release f2) in
              (b_ok, res))
        in
        let a_ok = barrier () in
        let res_a = FI.with_event_callback count_hits ~f:(fun () -> catch_context_release f1) in
        let b_ok, res_b = Stdlib.Domain.join dom_b in
        let live_after = count ctx0 "live_graph_execs" in
        let destroyed_after = count ctx0 "graph_execs_destroyed" in
        let third_hits = ref 0 in
        let res_third =
          FI.with_callback
            (function FI.Graph_exec_before_destroy -> Int.incr third_hits | _ -> ())
            ~f:(fun () -> catch_context_release f1)
        in
        let ac1 = AC.snapshot () in
        Stdio.eprintf
          "(not part of the golden) scenario11c (%s control): live=%d->%d->%d created_delta=%d \
           destroyed_delta=%d hits=%d third_hits=%d\n\
           %!"
          backend live0 live_cached live_after (created_cached - created0)
          (destroyed_after - destroyed0) (Atomic.get total_hits) !third_hits;
        p label
          (a_ok && b_ok
          && live_cached = live0 + 2
          && created_cached = created0 + 2
          && Result.is_ok res_a && Result.is_ok res_b && Result.is_ok res_third
          && Atomic.get total_hits = 2
          && live_after = live0
          && destroyed_after = destroyed0 + 2
          && !third_hits = 0
          && ac1.AC.live_working_pools = ac0.AC.live_working_pools
          && ac1.AC.live_constant_pools = ac0.AC.live_constant_pools
          && Verdict.within label got (expected_b_out 1) ~tol));

    (* 11d (gh-ocannl-2727): a sibling fork recaptures the very key whose destruction is failing.
       Domain A's release of [f1] pauses at [Graph_exec_before_destroy] for the only cached exec,
       outside [graph_cache.lock]; Domain B runs the routine on [f2] at the same binding, which
       captures a replacement under that key, syncs and reads it, and only then is A's destruction
       failed. Both execs must stay owned (counted live, neither destroyed), [f2] replays the
       replacement without a further capture, and a retry release of [f1] destroys both. Without a
       home for the failed exec beside the replay table it is stranded: the retry destroys one exec
       of the two created. *)
    in_leg ~leg:gpu_graph_leg
      "scenario 11d (gpu sibling recapture during failing destroy_graphs): the failed exec stays \
       owned beside the sibling's same-key replacement and a retry destroys both" (fun label ->
        let live0 = count ctx0 "live_graph_execs" in
        let created0 = count ctx0 "graph_execs_created" in
        let destroyed0 = count ctx0 "graph_execs_destroyed" in
        let ac0 = AC.snapshot () in
        let routine_name = "rh_gpu_11d" in
        let idx_sym, b_out, compiled, routine = compile_gpu_routine ~name:routine_name in
        let compiled = run_at compiled routine idx_sym 2 in
        Context.sync compiled;
        let created_cached = count ctx0 "graph_execs_created" in
        let f1 =
          Context.from_host compiled (make_node "rh_gpu_11d_u1") (make_nd "rh_gpu_11d_nd1")
        in
        let f2 =
          Context.from_host compiled (make_node "rh_gpu_11d_u2") (make_nd "rh_gpu_11d_nd2")
        in
        let f2, cleared_capture = overwrite f2 b_out in
        let a_paused = Atomic.make false in
        let sibling_done = Atomic.make false in
        let sibling_done_before_fail = ref false in
        let hits_a = ref 0 in
        let dom_b =
          Stdlib.Domain.spawn (fun () ->
              if not (await_flag ~seconds:5.0 a_paused) then Error "domain A never paused"
              else
                Exn.protect
                  ~finally:(fun () -> Atomic.set sibling_done true)
                  ~f:(fun () ->
                    match
                      let f2 = run_at f2 routine idx_sym 2 in
                      Context.sync f2;
                      Context.get_values f2 b_out
                    with
                    | vals -> Ok vals
                    | exception exn -> Error (Exn.to_string exn)))
        in
        let res_a =
          FI.with_event_callback
            (fun ev ->
              match (ev.point, ev.artifact) with
              | FI.Graph_exec_before_destroy, FI.Graph_capture { routine = r; _ }
                when String.equal r routine_name ->
                  Int.incr hits_a;
                  Atomic.set a_paused true;
                  sibling_done_before_fail := await_flag ~seconds:30.0 sibling_done;
                  failwith "rh_gpu_11d domain A destroy failure"
              | _ -> ())
            ~f:(fun () -> catch_context_release f1)
        in
        let res_b = Stdlib.Domain.join dom_b in
        let live_after_fail = count ctx0 "live_graph_execs" in
        let created_after_fail = count ctx0 "graph_execs_created" in
        let destroyed_after_fail = count ctx0 "graph_execs_destroyed" in
        let f2, cleared_replay = overwrite f2 b_out in
        let f2 = run_at f2 routine idx_sym 2 in
        Context.sync f2;
        let replay_vals = Context.get_values f2 b_out in
        let created_after_replay = count ctx0 "graph_execs_created" in
        let retry_hits = ref 0 in
        let res_retry =
          FI.with_callback
            (function FI.Graph_exec_before_destroy -> Int.incr retry_hits | _ -> ())
            ~f:(fun () -> catch_context_release f1)
        in
        let live_after_retry = count ctx0 "live_graph_execs" in
        let destroyed_after_retry = count ctx0 "graph_execs_destroyed" in
        let f2_hits = ref 0 in
        let res_f2 =
          FI.with_callback
            (function FI.Graph_exec_before_destroy -> Int.incr f2_hits | _ -> ())
            ~f:(fun () -> catch_context_release f2)
        in
        let created1 = count ctx0 "graph_execs_created" in
        let destroyed1 = count ctx0 "graph_execs_destroyed" in
        let ac1 = AC.snapshot () in
        Stdio.eprintf
          "(not part of the golden) scenario11d (%s): live=%d->%d->%d created_delta=%d->%d->%d \
           destroyed_delta=%d->%d->%d hits_a=%d retry_hits=%d f2_hits=%d sibling_first=%b a=%s b=%s\n\
           %!"
          backend live0 live_after_fail live_after_retry (created_cached - created0)
          (created_after_fail - created0) (created1 - created0)
          (destroyed_after_fail - destroyed0)
          (destroyed_after_retry - destroyed0)
          (destroyed1 - destroyed0) !hits_a !retry_hits !f2_hits !sibling_done_before_fail
          (match res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
          (match res_b with Ok _ -> "ok" | Error m -> "err:" ^ m);
        p label
          (created_cached = created0 + 1
          && cleared_capture && cleared_replay && !hits_a = 1 && !sibling_done_before_fail
          && (match res_a with
            | Error msg -> String.equal msg "rh_gpu_11d domain A destroy failure"
            | Ok () -> false)
          && created_after_fail = created0 + 2
          && destroyed_after_fail = destroyed0
          && live_after_fail = live0 + 2
          && created_after_replay = created_after_fail
          && Result.is_ok res_retry && !retry_hits = 2
          && destroyed_after_retry = destroyed0 + 2
          && live_after_retry = live0 && Result.is_ok res_f2 && !f2_hits = 0
          && created1 - created0 = destroyed1 - destroyed0
          && ac1.AC.live_working_pools = ac0.AC.live_working_pools
          && ac1.AC.live_constant_pools = ac0.AC.live_constant_pools
          && (match res_b with
            | Ok vals ->
                Verdict.within ~what_ran:"sibling capture" label vals (expected_b_out 2) ~tol
            | Error _ -> false)
          && Verdict.within ~what_ran:"sibling replay" label replay_vals (expected_b_out 2) ~tol));

    (* 11e (gh-ocannl-2727): an upload fork that outlives a successful release of its sibling and
       then runs the routine recaptures; its own release must destroy that capture, while a repeated
       release of the already-released sibling stays a no-op that leaves the survivor's capture
       alone. With one shared release action drained by the first release, the survivor's capture
       stayed live until garbage collection or exit. *)
    in_leg ~leg:gpu_graph_leg
      "scenario 11e (gpu surviving upload fork): a capture after the sibling's release is \
       destroyed by the survivor's own release, and the sibling's repeated release leaves it alone"
      (fun label ->
        let live0 = count ctx0 "live_graph_execs" in
        let created0 = count ctx0 "graph_execs_created" in
        let destroyed0 = count ctx0 "graph_execs_destroyed" in
        let ac0 = AC.snapshot () in
        let routine_name = "rh_gpu_11e" in
        let idx_sym, b_out, compiled, routine = compile_gpu_routine ~name:routine_name in
        let compiled = run_at compiled routine idx_sym 3 in
        Context.sync compiled;
        let f1 =
          Context.from_host compiled (make_node "rh_gpu_11e_u1") (make_nd "rh_gpu_11e_nd1")
        in
        let f2 =
          Context.from_host compiled (make_node "rh_gpu_11e_u2") (make_nd "rh_gpu_11e_nd2")
        in
        let release_counting ctx =
          let hits = ref 0 in
          let res =
            FI.with_callback
              (function FI.Graph_exec_before_destroy -> Int.incr hits | _ -> ())
              ~f:(fun () -> catch_context_release ctx)
          in
          (Result.is_ok res, !hits)
        in
        let ok1, hits1 = release_counting f1 in
        let live_after_f1 = count ctx0 "live_graph_execs" in
        let destroyed_after_f1 = count ctx0 "graph_execs_destroyed" in
        let f2, cleared = overwrite f2 b_out in
        let f2 = run_at f2 routine idx_sym 3 in
        Context.sync f2;
        let survivor_vals = Context.get_values f2 b_out in
        let live_recaptured = count ctx0 "live_graph_execs" in
        let created_recaptured = count ctx0 "graph_execs_created" in
        let ok_repeat, hits_repeat = release_counting f1 in
        let live_after_repeat = count ctx0 "live_graph_execs" in
        let ok2, hits2 = release_counting f2 in
        let live_after_f2 = count ctx0 "live_graph_execs" in
        let destroyed_after_f2 = count ctx0 "graph_execs_destroyed" in
        let ok_again, hits_again = release_counting f2 in
        let ac1 = AC.snapshot () in
        Stdio.eprintf
          "(not part of the golden) scenario11e (%s): live=%d->%d->%d->%d->%d created_delta=%d \
           destroyed_delta=%d->%d hits=%d,%d,%d,%d\n\
           %!"
          backend live0 live_after_f1 live_recaptured live_after_repeat live_after_f2
          (created_recaptured - created0) (destroyed_after_f1 - destroyed0)
          (destroyed_after_f2 - destroyed0) hits1 hits_repeat hits2 hits_again;
        p label
          (ok1 && cleared && hits1 = 1 && live_after_f1 = live0
          && destroyed_after_f1 = destroyed0 + 1
          && created_recaptured = created0 + 2
          && live_recaptured = live0 + 1
          && ok_repeat && hits_repeat = 0
          && live_after_repeat = live0 + 1
          && ok2 && hits2 = 1 && live_after_f2 = live0
          && destroyed_after_f2 = destroyed0 + 2
          && ok_again && hits_again = 0
          && ac1.AC.live_working_pools = ac0.AC.live_working_pools
          && ac1.AC.live_constant_pools = ac0.AC.live_constant_pools
          && Verdict.within ~what_ran:"survivor" label survivor_vals (expected_b_out 3) ~tol));

    (* 11f (gh-ocannl-2727): the retry contract across three upload forks. [f1] releases cleanly;
       [f2] recaptures and its release fails, leaving its routine release queued; [f3] recaptures
       the same key. A repeated release of the released [f1] is then a retry, not a no-op: it runs
       the queued release, which destroys the failed exec and [f3]'s live replacement. [f3] stays
       runnable (it captures afresh), its own release destroys that capture, and a later retry of
       [f2] finds nothing left. Every exec created is destroyed exactly once, none stranded. *)
    in_leg ~leg:gpu_graph_leg
      "scenario 11f (gpu three upload forks): a repeated release retries a sibling's queued failed \
       release, the survivor recaptures and its own release destroys that, nothing stranded"
      (fun label ->
        let live0 = count ctx0 "live_graph_execs" in
        let created0 = count ctx0 "graph_execs_created" in
        let destroyed0 = count ctx0 "graph_execs_destroyed" in
        let ac0 = AC.snapshot () in
        let routine_name = "rh_gpu_11f" in
        let idx_sym, b_out, compiled, routine = compile_gpu_routine ~name:routine_name in
        let compiled = run_at compiled routine idx_sym 1 in
        Context.sync compiled;
        let f1 =
          Context.from_host compiled (make_node "rh_gpu_11f_u1") (make_nd "rh_gpu_11f_nd1")
        in
        let f2 =
          Context.from_host compiled (make_node "rh_gpu_11f_u2") (make_nd "rh_gpu_11f_nd2")
        in
        let f3 =
          Context.from_host compiled (make_node "rh_gpu_11f_u3") (make_nd "rh_gpu_11f_nd3")
        in
        let release_counting ?fail ctx =
          let hits = ref 0 in
          let res =
            FI.with_callback
              (function
                | FI.Graph_exec_before_destroy -> (
                    Int.incr hits;
                    match fail with Some msg -> failwith msg | None -> ())
                | _ -> ())
              ~f:(fun () -> catch_context_release ctx)
          in
          (res, !hits)
        in
        let capture_on ctx =
          let ctx, cleared = overwrite ctx b_out in
          let ctx = run_at ctx routine idx_sym 1 in
          Context.sync ctx;
          (ctx, cleared, Context.get_values ctx b_out)
        in
        let res1, hits1 = release_counting f1 in
        let f2, cleared2, vals2 = capture_on f2 in
        let res2, hits2 = release_counting ~fail:"rh_gpu_11f f2 destroy failure" f2 in
        let live_after_f2 = count ctx0 "live_graph_execs" in
        let f3, cleared3, vals3 = capture_on f3 in
        let live_before_retry = count ctx0 "live_graph_execs" in
        let created_before_retry = count ctx0 "graph_execs_created" in
        let res_retry, hits_retry = release_counting f1 in
        let live_after_retry = count ctx0 "live_graph_execs" in
        let destroyed_after_retry = count ctx0 "graph_execs_destroyed" in
        let f3, cleared3', vals3' = capture_on f3 in
        let res3, hits3 = release_counting f3 in
        let res2', hits2' = release_counting f2 in
        let live1 = count ctx0 "live_graph_execs" in
        let created1 = count ctx0 "graph_execs_created" in
        let destroyed1 = count ctx0 "graph_execs_destroyed" in
        let ac1 = AC.snapshot () in
        Stdio.eprintf
          "(not part of the golden) scenario11f (%s): live=%d->%d->%d->%d created_delta=%d->%d \
           destroyed_delta=%d->%d hits=%d,%d,%d,%d,%d\n\
           %!"
          backend live_after_f2 live_before_retry live_after_retry live1
          (created_before_retry - created0) (created1 - created0)
          (destroyed_after_retry - destroyed0)
          (destroyed1 - destroyed0) hits1 hits2 hits_retry hits3 hits2';
        p label
          (Result.is_ok res1 && hits1 = 1 && cleared2
          && (match res2 with
            | Error msg -> String.equal msg "rh_gpu_11f f2 destroy failure"
            | Ok () -> false)
          && hits2 = 1
          && live_after_f2 = live0 + 1
          && cleared3
          && live_before_retry = live0 + 2
          && created_before_retry = created0 + 3
          && Result.is_ok res_retry && hits_retry = 2 && live_after_retry = live0
          && destroyed_after_retry = destroyed0 + 3
          && cleared3' && Result.is_ok res3 && hits3 = 1 && Result.is_ok res2' && hits2' = 0
          && live1 = live0
          && created1 = created0 + 4
          && destroyed1 = destroyed0 + 4
          && ac1.AC.live_working_pools = ac0.AC.live_working_pools
          && ac1.AC.live_constant_pools = ac0.AC.live_constant_pools
          && Verdict.within ~what_ran:"f2 capture" label vals2 (expected_b_out 1) ~tol
          && Verdict.within ~what_ran:"f3 capture" label vals3 (expected_b_out 1) ~tol
          && Verdict.within ~what_ran:"f3 recapture" label vals3' (expected_b_out 1) ~tol))
  in

  (* Scenario 12 (gh-ocannl-2807, through [Context]): a [Context.add_release_hook] registration
     belongs to the release unit it was registered on. Sibling upload forks [f1], [f2] come from
     [c0]: [f1] is a linear upload (one unit with [c0]), [f2] a fork. Run on the ambient backend, so
     a device leg releases device contexts, and on [multidev_cc]. *)
  let scenario12 ~label ctx_root =
    let ac0 = AC.snapshot () in
    let backend = Context.backend_name ctx_root in
    let nd0 = make_nd ~offset:40 "rh_s12_nd0" in
    let nd2 = make_nd ~offset:50 "rh_s12_nd2" in
    let lineage tag =
      let tn0 = make_node ("rh_s12_" ^ tag ^ "_c0") in
      let tn2 = make_node ("rh_s12_" ^ tag ^ "_f2") in
      let c0 =
        Context.from_host (Context.decide_readings ~skip_empty:false ctx_root ([], [], [])) tn0 nd0
      in
      let f1 () = Context.from_host c0 (make_node ("rh_s12_" ^ tag ^ "_f1")) nd0 in
      let f2 () = Context.from_host c0 tn2 nd2 in
      let units_ok f1 f2 =
        Context.same_release_unit c0 f1 && not (Context.same_release_unit f1 f2)
      in
      (c0, f1, f2, units_ok, tn2)
    in
    let counter () =
      let n = Atomic.make 0 in
      ((fun () -> Atomic.incr n), fun () -> Atomic.get n)
    in
    let eq3 (a, b, c) (x, y, z) = a = x && b = y && c = z in
    let show (a, b, c) = Printf.sprintf "%d,%d,%d" a b c in
    let reads_nd2 f2 tn2 =
      match Context.get_values f2 tn2 with
      | [| a; b; c; d |] -> Float.(a = 51. && b = 52. && c = 53. && d = 54.)
      | _ -> false
      | exception _ -> false
    in

    (* 12a: the issue's case. [h2] is registered on live [f2] before [f1]'s first release, [h2']
       after it; neither may run at [f1]'s first or repeated release. A shared queue runs [h2] at
       [f1]'s first release and [h2'] at its repeated one. *)
    let _c0, f1, f2, units_ok, tn2 = lineage "a" in
    let f1 = f1 () in
    let f2 = f2 () in
    let units_a = units_ok f1 f2 in
    let h1, n1 = counter () and h2, n2 = counter () and h2', n2' = counter () in
    Context.add_release_hook f1 h1;
    Context.add_release_hook f2 h2;
    let res_first = catch_context_release f1 in
    let after_first = (n1 (), n2 ()) in
    Context.add_release_hook f2 h2';
    let res_repeat = catch_context_release f1 in
    let after_repeat = (n1 (), n2 (), n2' ()) in
    let f2_live = reads_nd2 f2 tn2 in
    let res_f2 = catch_context_release f2 in
    let after_f2 = (n1 (), n2 (), n2' ()) in
    let res_again = Result.all_unit [ catch_context_release f1; catch_context_release f2 ] in
    let after_again = (n1 (), n2 (), n2' ()) in
    Stdio.eprintf
      "(not part of the golden) scenario12a (%s on %s): first=%d,%d repeat=%s f2=%s again=%s\n%!"
      label backend (fst after_first) (snd after_first) (show after_repeat) (show after_f2)
      (show after_again);
    p
      ("scenario 12a (" ^ label
     ^ "): a released fork's first and repeated releases run its own hook once and none its live \
        sibling registered before or after")
      (units_a && Result.is_ok res_first
      && fst after_first = 1
      && snd after_first = 0
      && Result.is_ok res_repeat
      && eq3 after_repeat (1, 0, 0)
      && f2_live && Result.is_ok res_f2
      && eq3 after_f2 (1, 1, 1)
      && Result.is_ok res_again
      && eq3 after_again (1, 1, 1));

    (* 12b: a hook registered on [c0] belongs to [c0]'s unit, which [f1] continues: the fork [f2]
       taken after the registration does not inherit it, so [f2]'s release leaves it alone and
       [f1]'s runs it. *)
    let c0, f1, f2, units_ok, _ = lineage "b" in
    let hc, nc = counter () in
    Context.add_release_hook c0 hc;
    let f1 = f1 () in
    let f2 = f2 () in
    let units_b = units_ok f1 f2 in
    let res_f2 = catch_context_release f2 in
    let after_f2 = nc () in
    let res_f1 = catch_context_release f1 in
    let after_f1 = nc () in
    let res_again = Result.all_unit [ catch_context_release f2; catch_context_release c0 ] in
    let after_again = nc () in
    Stdio.eprintf
      "(not part of the golden) scenario12b (%s on %s): after_fork=%d after_unit=%d again=%d\n%!"
      label backend after_f2 after_f1 after_again;
    p
      ("scenario 12b (" ^ label
     ^ "): a hook runs at its own unit's release, through any value of it, and not at the release \
        of a fork taken after the registration")
      (units_b && Result.is_ok res_f2 && after_f2 = 0 && Result.is_ok res_f1 && after_f1 = 1
     && Result.is_ok res_again && after_again = 1);

    (* 12c: a hook that raises stays with its unit. [f1]'s [h_fail] raises on its first attempt
       beside [h_ok]; the sibling [f2]'s release in between runs only [f2]'s own [h_sib], and [f1]'s
       retry runs only [h_fail], which then succeeds. *)
    let _c0, f1, f2, units_ok, _ = lineage "c" in
    let f1 = f1 () in
    let f2 = f2 () in
    let units_c = units_ok f1 f2 in
    let fail_attempts = Atomic.make 0 in
    let h_fail () =
      if Atomic.fetch_and_add fail_attempts 1 = 0 then failwith "rh_s12c owner hook failure"
    in
    let h_ok, n_ok = counter () and h_sib, n_sib = counter () in
    Context.add_release_hook f1 h_ok;
    Context.add_release_hook f1 h_fail;
    Context.add_release_hook f2 h_sib;
    let res_first = catch_context_release f1 in
    let after_first = (Atomic.get fail_attempts, n_ok (), n_sib ()) in
    let res_sib = catch_context_release f2 in
    let after_sib = (Atomic.get fail_attempts, n_ok (), n_sib ()) in
    let res_retry = catch_context_release f1 in
    let after_retry = (Atomic.get fail_attempts, n_ok (), n_sib ()) in
    let res_again = Result.all_unit [ catch_context_release f1; catch_context_release f2 ] in
    let after_again = (Atomic.get fail_attempts, n_ok (), n_sib ()) in
    Stdio.eprintf
      "(not part of the golden) scenario12c (%s on %s): first=%s sib=%s retry=%s again=%s\n%!" label
      backend (show after_first) (show after_sib) (show after_retry) (show after_again);
    p
      ("scenario 12c (" ^ label
     ^ "): a failed hook is retried by its own unit's repeated release, never by a sibling's")
      (units_c
      && (match res_first with
        | Error msg -> String.equal msg "rh_s12c owner hook failure"
        | Ok () -> false)
      && eq3 after_first (1, 1, 0)
      && Result.is_ok res_sib
      && eq3 after_sib (1, 1, 1)
      && Result.is_ok res_retry
      && eq3 after_retry (2, 1, 1)
      && Result.is_ok res_again
      && eq3 after_again (2, 1, 1));
    let ac1 = AC.snapshot () in
    p
      ("scenario 12 (" ^ label ^ "): all working pools cleanly freed")
      (ac1.AC.live_working_pools = ac0.AC.live_working_pools)
  in
  scenario12 ~label:"ambient backend" (Context.auto ());
  scenario12 ~label:"multidev_cc" (Context.cpu ~threads:2 ());
  ()
