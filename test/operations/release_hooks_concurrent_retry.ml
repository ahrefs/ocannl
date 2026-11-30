(* gh-ocannl-2547: [Backends.finalize] runs [ctx.release_hooks] outside [ctx.finalized]'s pool
   cleanup so a failing hook leaves pools freed while remaining queued for retry. Upload forks share
   [release_hooks] across independent [finalized] flags and can be released concurrently from
   different domains, and two domains can concurrently retry a finalized context.

   This test runs on [multidev_cc] and [cc] and exercises five concurrent two-domain scenarios using
   the existing [Resource_fault_injection] ([Graph_exec_before_destroy]) seam: (1) deterministic
   in-flight retry on an already-finalized [multidev_cc] context, (2) deterministic in-flight
   concurrent release of two real [init_from_host] upload forks on [multidev_cc] sharing
   [release_hooks] with distinct [finalized] flags, (3) a 250-trial stress race on concurrent
   failing upload-fork retries on [multidev_cc] followed by an uninjected cleanup finalize (zero
   dropped hooks, zero silent-ok returns, zero overlaps), (4) multi-hook partial failure ([h_ok;
   h_fail; h_fail2]) under concurrent retry plus an uninjected concurrent control on [multidev_cc],
   and (5) concurrent first-time release of two unfinalized [init_from_host] upload forks on [cc],
   where both domains enter the [CAS finalized false true] cleanup path concurrently and reach
   [run_release_hooks] directly. *)

open Base
open Verdict.Claims
module BI = Ir.Backend_intf
module FI = Ir.Resource_fault_injection
module AC = Ir.Alloc_census
module Backends = Context.Backends

type signal = { mutex : Stdlib.Mutex.t; cond : Stdlib.Condition.t; mutable raised : bool }

let make_signal () =
  { mutex = Stdlib.Mutex.create (); cond = Stdlib.Condition.create (); raised = false }

let raise_signal s =
  Stdlib.Mutex.protect s.mutex (fun () ->
      s.raised <- true;
      Stdlib.Condition.broadcast s.cond)

let await_signal s =
  Stdlib.Mutex.protect s.mutex (fun () ->
      while not s.raised do
        Stdlib.Condition.wait s.cond s.mutex
      done)

let make_barrier () =
  let mutex = Stdlib.Mutex.create () in
  let cond = Stdlib.Condition.create () in
  let arrived = ref 0 in
  fun () ->
    Stdlib.Mutex.protect mutex (fun () ->
        Int.incr arrived;
        if !arrived >= 2 then Stdlib.Condition.broadcast cond
        else
          while !arrived < 2 do
            Stdlib.Condition.wait cond mutex
          done)

let catch_finalize (type d r e) ((module B) : (d, r, e) Backends.backend_module) c =
  match Backends.finalize (module B) c with () -> Ok () | exception Failure msg -> Error msg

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

let make_nd label =
  Ir.Ndarray.init_array ~debug:label Ir.Ops.single ~dims:[| 4 |] ~padding:None ~f:(fun i ->
      Float.of_int (i.(0) + 1))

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
            (* Initial finalize commits [finalized = true], while the hook fails and stays
               queued. *)
            let initial_res =
              FI.with_event_callback
                (fun ev ->
                  if FI.equal_point ev.point FI.Graph_exec_before_destroy then
                    failwith "rh_inflight initial failure")
                ~f:(fun () -> catch_finalize (module B) c)
            in
            let a_in_hook = make_signal () in
            let b_ready = make_signal () in
            let dom_b =
              Stdlib.Domain.spawn (fun () ->
                  await_signal a_in_hook;
                  raise_signal b_ready;
                  FI.with_event_callback (fun _ -> ()) ~f:(fun () -> catch_finalize (module B) c))
            in
            let res_a =
              FI.with_event_callback
                (fun ev ->
                  if FI.equal_point ev.point FI.Graph_exec_before_destroy then (
                    raise_signal a_in_hook;
                    await_signal b_ready;
                    Unix.sleepf 0.005;
                    failwith "rh_inflight domain A failure"))
                ~f:(fun () -> catch_finalize (module B) c)
            in
            let res_b = Stdlib.Domain.join dom_b in
            let attempts_after_pair = Atomic.get attempts in
            let succeeded_after_pair = Atomic.get succeeded in
            (* Subsequent finalize must be a no-op once the hook has succeeded. *)
            let res_third = catch_finalize (module B) c in
            let attempts_after_third = Atomic.get attempts in
            Stdio.eprintf
              "(not part of the golden) scenario1: initial=%s a=%s b=%s attempts=%d->%d succeeded=%d\n\
               %!"
              (match initial_res with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match res_b with Ok () -> "ok" | Error m -> "err:" ^ m)
              attempts_after_pair attempts_after_third succeeded_after_pair;
            p "scenario 1 (finalized retry): initial finalize commits flag and reports hook failure"
              (Atomic.get c.BI.finalized
              &&
              match initial_res with
              | Error msg -> String.equal msg "rh_inflight initial failure"
              | Ok () -> false);
            p "scenario 1 (finalized retry): failing domain preserves its hook exception"
              (match res_a with
              | Error msg -> String.equal msg "rh_inflight domain A failure"
              | Ok () -> false);
            p "scenario 1 (finalized retry): concurrent domain waits, retries failed hook, succeeds"
              (Result.is_ok res_b && succeeded_after_pair = 1 && attempts_after_pair = 3);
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
            let a_in_hook = make_signal () in
            let b_ready = make_signal () in
            let dom_b =
              Stdlib.Domain.spawn (fun () ->
                  await_signal a_in_hook;
                  raise_signal b_ready;
                  FI.with_event_callback (fun _ -> ()) ~f:(fun () -> catch_finalize (module B) f2))
            in
            let res_a =
              FI.with_event_callback
                (fun ev ->
                  if FI.equal_point ev.point FI.Graph_exec_before_destroy then (
                    raise_signal a_in_hook;
                    await_signal b_ready;
                    Unix.sleepf 0.005;
                    failwith "rh_fork domain A failure"))
                ~f:(fun () -> catch_finalize (module B) f1)
            in
            let res_b = Stdlib.Domain.join dom_b in
            let attempts_after_pair = Atomic.get attempts in
            let succeeded_after_pair = Atomic.get succeeded in
            let res_third = catch_finalize (module B) f1 in
            let attempts_after_third = Atomic.get attempts in
            Stdio.eprintf
              "(not part of the golden) scenario2: f2_init=%s a=%s b=%s attempts=%d->%d succeeded=%d\n\
               %!"
              (match f2_init_res with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match res_b with Ok () -> "ok" | Error m -> "err:" ^ m)
              attempts_after_pair attempts_after_third succeeded_after_pair;
            p "scenario 2 (upload forks): forks have distinct finalized flags and share hooks"
              (forks_distinct_finalized && forks_share_hooks && Atomic.get f2.BI.finalized
              &&
              match f2_init_res with
              | Error msg -> String.equal msg "rh_fork f2 initial failure"
              | Ok () -> false);
            p "scenario 2 (upload forks): failing fork reports error and sibling retries to success"
              ((match res_a with
                 | Error msg -> String.equal msg "rh_fork domain A failure"
                 | Ok () -> false)
              && Result.is_ok res_b && succeeded_after_pair = 1 && attempts_after_pair = 3);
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
             return [Ok ()], and the hook must never overlap with itself. *)
          let () =
            let trials = 250 in
            let dropped = ref 0 in
            let silent_ok = ref 0 in
            let overlaps = ref 0 in
            let bad_attempt_counts = ref 0 in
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
                    barrier ();
                    FI.with_event_callback (spin_fail "rh_stress B") ~f:(fun () ->
                        catch_finalize (module B) f2))
              in
              let res_a =
                barrier ();
                FI.with_event_callback (spin_fail "rh_stress A") ~f:(fun () ->
                    catch_finalize (module B) f1)
              in
              let res_b = Stdlib.Domain.join dom_b in
              if Result.is_ok res_a || Result.is_ok res_b then Int.incr silent_ok;
              if Atomic.get overlap then Int.incr overlaps;
              (* Cleanup retry with no fault injection: must run the preserved failed hook once. *)
              let res_cleanup = catch_finalize (module B) f1 in
              if (not (Result.is_ok res_cleanup)) || Atomic.get succeeded <> 1 then Int.incr dropped;
              if Atomic.get attempts <> 5 then Int.incr bad_attempt_counts
            done;
            Stdio.eprintf
              "(not part of the golden) scenario3 (%d trials): dropped=%d silent_ok=%d overlaps=%d \
               bad_attempts=%d\n\
               %!"
              trials !dropped !silent_ok !overlaps !bad_attempt_counts;
            p "scenario 3 (stress): zero failed hooks dropped across concurrent fork releases"
              (!dropped = 0);
            p "scenario 3 (stress): neither failing domain silently returned ok" (!silent_ok = 0);
            p "scenario 3 (stress): zero concurrent overlaps and exact retry count per trial"
              (!overlaps = 0 && !bad_attempt_counts = 0)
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
            (* Push [h_fail2], [h_fail1], then [h_ok] so execution order is [h_ok], [h_fail1],
               [h_fail2]. On Domain A, [h_ok] succeeds while both [h_fail1] and [h_fail2] fail;
               Domain A must report the first failure ([h_fail1]), and Domain B must retry ONLY
               [h_fail1] and [h_fail2] in order until both succeed. *)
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
            let a_in_fail = make_signal () in
            let b_ready = make_signal () in
            let dom_b =
              Stdlib.Domain.spawn (fun () ->
                  await_signal a_in_fail;
                  raise_signal b_ready;
                  FI.with_event_callback
                    (fun ev ->
                      match (ev.point, ev.artifact) with
                      | FI.Graph_exec_before_destroy, FI.Graph_capture { key = Some k; _ } ->
                          retry_order := k :: !retry_order
                      | _ -> ())
                    ~f:(fun () -> catch_finalize (module B) c))
            in
            let res_a =
              FI.with_event_callback
                (fun ev ->
                  match (ev.point, ev.artifact) with
                  | FI.Graph_exec_before_destroy, FI.Graph_capture { key = Some "fail"; _ } ->
                      raise_signal a_in_fail;
                      await_signal b_ready;
                      Unix.sleepf 0.005;
                      failwith "rh_multi h_fail failure"
                  | FI.Graph_exec_before_destroy, FI.Graph_capture { key = Some "fail2"; _ } ->
                      failwith "rh_multi h_fail2 failure"
                  | _ -> ())
                ~f:(fun () -> catch_finalize (module B) c)
            in
            let res_b = Stdlib.Domain.join dom_b in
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
              (match res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
              (match res_b with Ok () -> "ok" | Error m -> "err:" ^ m);
            p "scenario 4 (multi-hook): succeeding hook runs exactly once, never re-run on retry"
              (ok_after_pair = 1 && ok_after_third = 1 && Atomic.get ok_succeeded = 1);
            p
              "scenario 4 (multi-hook): both failing hooks retry in order with first failure \
               reported"
              ((match res_a with
                 | Error msg -> String.equal msg "rh_multi h_fail failure"
                 | Ok () -> false)
              && Result.is_ok res_b && Result.is_ok res_third && fail_attempts_after_pair = 2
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
                  barrier ();
                  catch_finalize (module B) f_ctrl2)
            in
            let res_a =
              barrier ();
              catch_finalize (module B) f_ctrl1
            in
            let res_b = Stdlib.Domain.join dom_b in
            let res_third = catch_finalize (module B) f_ctrl1 in
            p "control (uninjected concurrent): each hook runs exactly once with no overlap"
              (Result.is_ok res_a && Result.is_ok res_b && Result.is_ok res_third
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
  (* Scenario 5 (cc): concurrent two-domain release of two UNFINALIZED upload forks sharing
     [release_hooks]. Unlike [Multidev.await] (which asserts [Domain.is_main_domain ()]),
     [Sync.await] permits both domains to enter the [CAS finalized false true] cleanup branch
     concurrently and reach [run_release_hooks] directly from both forks. *)
  let cc_wrapped = Backends.make_context Backends.Cc in
  let cc_name = Backends.backend_name (Backends.wrapped_backend cc_wrapped) in
  p "scenario 5 runs on cc" (String.equal cc_name "cc");
  Backends.query cc_wrapped
    {
      q =
        (fun (type d r e) ((module B) : (d, r, e) Backends.backend_module) root ->
          let device_id = root.BI.device.device_id in
          let ac0 = AC.snapshot () in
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
          let a_in_hook = make_signal () in
          let b_ready = make_signal () in
          let dom_b =
            Stdlib.Domain.spawn (fun () ->
                await_signal a_in_hook;
                raise_signal b_ready;
                FI.with_event_callback (fun _ -> ()) ~f:(fun () -> catch_finalize (module B) f2))
          in
          let res_a =
            FI.with_event_callback
              (fun ev ->
                if FI.equal_point ev.point FI.Graph_exec_before_destroy then (
                  raise_signal a_in_hook;
                  await_signal b_ready;
                  Unix.sleepf 0.005;
                  failwith "rh_cc_unfinalized domain A failure"))
              ~f:(fun () -> catch_finalize (module B) f1)
          in
          let res_b = Stdlib.Domain.join dom_b in
          let attempts_after_pair = Atomic.get attempts in
          let succeeded_after_pair = Atomic.get succeeded in
          let res_third = catch_finalize (module B) f1 in
          let attempts_after_third = Atomic.get attempts in
          let ac1 = AC.snapshot () in
          Stdio.eprintf
            "(not part of the golden) scenario5 (cc): a=%s b=%s attempts=%d->%d succeeded=%d\n%!"
            (match res_a with Ok () -> "ok" | Error m -> "err:" ^ m)
            (match res_b with Ok () -> "ok" | Error m -> "err:" ^ m)
            attempts_after_pair attempts_after_third succeeded_after_pair;
          p
            "scenario 5 (cc unfinalized forks): concurrent first-time fork releases serialize and \
             retry failed hook to success"
            ((match res_a with
               | Error msg -> String.equal msg "rh_cc_unfinalized domain A failure"
               | Ok () -> false)
            && Result.is_ok res_b && Result.is_ok res_third && succeeded_after_pair = 1
            && attempts_after_pair = 2
            && attempts_after_third = attempts_after_pair
            && (not (Atomic.get overlap))
            && ac1.AC.live_working_pools = ac0.AC.live_working_pools
            && ac1.AC.contexts_created - ac1.AC.contexts_released
               = ac0.AC.contexts_created - ac0.AC.contexts_released));
    }
