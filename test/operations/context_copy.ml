(* Context.copy (archive/docs/proposals/backend-singletons-context-copy.md): same-backend copies
   pair-match Backends.wrapped_context to dispatch onto the backend's device_to_device transfer
   machinery; cross-backend copies fall back to a host round-trip. Backends are pinned explicitly
   (cc / multidev_cc, always available) so the output is deterministic regardless of the configured
   default backend.

   Scenarios: 1. On-device copy into a context lacking the node (the init_from_device path: allocate
   + copy). 2. On-device copy when both contexts hold the node (the transfer-routine path),
   overwriting the destination's values. 3. Fallback for a node with no device buffer in the source:
   host-init literal data reaches the destination via the host round-trip. 4. Cross-backend (cc ->
   multidev_cc) host round-trip. 5. ~into_merge_buffer:Copy plus a %cd consumer of [t.merge]: the
   copy returns a context carrying the merge-buffer node, against which compiling the consumer
   statically verifies (gh-ocannl-288); compiling the same consumer against a context with no prior
   transfer fails the static check. 6. (gh-ocannl-1623, on the SELECTED backend) repeated copies --
   into an existing buffer, into a fresh destination followed by overwrites, and into the merge
   buffer -- keep the destination's lifecycle depth constant, and a copy's result is its
   destination's release unit, in both directions. The destination's execution ledger stays the same
   size through all three (gh-ocannl-1654: a merge fill retires its predecessor's records, its name
   included), and a consumer of a superseded fill is refused, naming it. *)

open Base
open Stdio
open Ocannl
open Operation.DSL_modules
module IDX = Train.IDX
module Tn = Ir.Tnode

let show label ctx tn =
  printf "%s:" label;
  Array.iter (Context.get_values ctx tn) ~f:(fun v -> printf " %.1f" v);
  printf "\n"

let scenario_on_device () =
  printf "=== 1+2. On-device copy: fresh destination, then overwrite ===\n";
  Tensor.unsafe_reinitialize ();
  let ctx = Context.cpu () in
  let%op t = [ 1.; 2.; 3. ] + [ 10.; 20.; 30. ] in
  let src = Train.forward_once ctx t in
  let dst = Context.cpu () in
  Verdict.p "destination lacks the node before copy" (not (Context.mem dst t.Tensor.value));
  let dst = Context.copy ~src ~dst t.Tensor.value in
  Verdict.p "destination has the node after copy" (Context.mem dst t.Tensor.value);
  show "copied (expect 11 22 33)" dst t.Tensor.value;
  (* Both contexts hold the node now: the second copy goes through the transfer routine. *)
  let src = Context.set_values src t.Tensor.value [| 100.; 200.; 300. |] in
  let dst = Context.copy ~src ~dst t.Tensor.value in
  show "re-copied (expect 100 200 300)" dst t.Tensor.value

let scenario_host_init_fallback () =
  printf "=== 3. Source-absent node: host-init data via the round-trip fallback ===\n";
  Tensor.unsafe_reinitialize ();
  let src = Context.cpu () in
  let dst = Context.cpu () in
  let nd =
    Ir.Ndarray.init_array ~debug:"c" Ir.Ops.single ~dims:[| 2 |] ~padding:None ~f:(fun idx ->
        5. +. Float.of_int idx.(0))
  in
  let c = TDSL.wrap ~l:"c" nd () in
  (* [c] was never computed in [src]; its value lives in host-init data only. *)
  Verdict.p "source lacks the node (host-init data only)" (not (Context.mem src c.Tensor.value));
  let dst = Context.copy ~src ~dst c.Tensor.value in
  show "copied (expect 5 6)" dst c.Tensor.value

let scenario_cross_backend () =
  printf "=== 4. Cross-backend copy (cc -> multidev_cc) ===\n";
  Tensor.unsafe_reinitialize ();
  let ctx = Context.cpu () in
  (* 0.4 rather than 0.25: 2.25 is a representable %.1f tie, which glibc rounds to even ("2.2") but
     the Windows CRT rounds away from zero ("2.3"), making the output platform-dependent. *)
  let%op t = [ 1.; 2. ] + [ 0.5; 0.4 ] in
  let src = Train.forward_once ctx t in
  let dst = Context.cpu ~threads:4 () in
  let dst = Context.copy ~src ~dst t.Tensor.value in
  show "copied (expect 1.5 2.4)" dst t.Tensor.value;
  printf "backends: %s -> %s\n" (Context.backend_name src) (Context.backend_name dst)

let scenario_merge_buffer () =
  printf "=== 5. Merge-buffer copy + statically verified consumer ===\n";
  Tensor.unsafe_reinitialize ();
  let%op t = [ 1.; 2.; 3. ] + [ 10.; 20.; 30. ] in
  let fwd = Train.forward t in
  let compiled_a, routine_a = Train.to_routine (Context.cpu ()) IDX.empty fwd in
  let ctx_a = Context.run compiled_a routine_a in
  let compiled_b, routine_b = Train.to_routine (Context.cpu ()) IDX.empty fwd in
  let ctx_b = Context.run compiled_b routine_b in
  let ctx_a = Context.set_values ctx_a t.Tensor.value [| 1.; 1.; 1. |] in
  (* Consuming the merge buffer without a prior transfer must fail the static check. *)
  let consumer = [%cd t =+ t.merge] in
  let consumer =
    { consumer with asgns = Ir.Assignments.Block_comment ("merge_consume", consumer.asgns) }
  in
  (try
     let (_ : Context.t * Context.routine) = Context.compile ctx_b consumer IDX.empty in
     printf "UNEXPECTED: consumer compiled without a merge-buffer transfer\n"
   with Utils.User_error msg -> printf "consumer against a transfer-less context: %s\n" msg);
  (* Copy A's values into B's merge buffer, then consume: t_b += t_a.merge. *)
  let ctx_b = Context.copy ~into_merge_buffer:Copy ~src:ctx_a ~dst:ctx_b t.Tensor.value in
  let ctx_b, consume = Context.compile ctx_b consumer IDX.empty in
  let ctx_b = Context.run ctx_b consume in
  show "b after b += a.merge (expect 12 23 34)" ctx_b t.Tensor.value

let scenario_copy_chain () =
  printf "=== 6. Repeated copies keep the lifecycle chain bounded (gh-ocannl-1623) ===\n";
  Tensor.unsafe_reinitialize ();
  let%op t = [ 1.; 2.; 3. ] + [ 10.; 20.; 30. ] in
  let fwd = Train.forward t in
  let root () =
    let compiled, routine = Train.to_routine (Context.auto ()) IDX.empty fwd in
    Context.run compiled routine
  in
  let tn = t.Tensor.value in
  let iterations = 1000 in
  let values i = [| Float.of_int i; Float.of_int (i + 1); Float.of_int (i + 2) |] in
  (* Copy [src] into [dst] [iterations] times, changing the source every 250 copies and reading the
     destination back after each such copy; returns the final destination, every sampled depth and
     whether every read-back matched. *)
  let copy_loop ?into_merge_buffer ~src ~dst () =
    let src = ref src and dst = ref dst and depths = ref [] and matched = ref true in
    let entries = ref [] in
    for i = 1 to iterations do
      let changing = i % 250 = 0 in
      if changing then src := Context.set_values !src tn (values i);
      dst := Context.copy ?into_merge_buffer ~src:!src ~dst:!dst tn;
      depths := Context.lifecycle_depth !dst :: !depths;
      if i % 100 = 0 then entries := Context.ledger_entries !dst :: !entries;
      if changing && Option.is_none into_merge_buffer then
        matched := !matched && Poly.equal (Context.get_values !dst tn) (values i)
    done;
    (!src, !dst, (!depths, !entries), !matched)
  in
  let same_ledger label ~initial entries =
    Verdict.p_all (label ^ ": every sampled ledger size is the initial one") entries ~f:(fun n ->
        n = initial)
  in
  let ctx_a = root () and ctx_b = root () in
  let depth_b = Context.lifecycle_depth ctx_b in
  let ledger_b = Context.ledger_entries ctx_b in
  Verdict.p "a compiled destination has a lifecycle ancestor" (depth_b >= 1);
  let ctx_a, ctx_b, (depths, entries), matched = copy_loop ~src:ctx_a ~dst:ctx_b () in
  same_ledger "copies into an existing buffer" ~initial:ledger_b entries;
  Verdict.p_all "copies into an existing buffer: every sampled depth is the initial one" depths
    ~f:(fun d -> d = depth_b);
  Verdict.p "copies into an existing buffer: each changed value reached the destination" matched;
  let ctx_c = Context.auto () in
  Verdict.p "a fresh root is at depth 0" (Context.lifecycle_depth ctx_c = 0);
  let ctx_c = Context.copy ~src:ctx_a ~dst:ctx_c tn in
  let ledger_c = Context.ledger_entries ctx_c in
  let ctx_a, ctx_c, (depths, entries), matched = copy_loop ~src:ctx_a ~dst:ctx_c () in
  same_ledger "a fresh destination, then overwrites" ~initial:ledger_c entries;
  Verdict.p_all "a fresh destination, then overwrites: every sampled depth is 0" (0 :: depths)
    ~f:(fun d -> d = 0);
  Verdict.p "a fresh destination, then overwrites: each changed value reached it" matched;
  let ctx_b = Context.copy ~into_merge_buffer:Copy ~src:ctx_a ~dst:ctx_b tn in
  let ledger_m = Context.ledger_entries ctx_b in
  let ctx_a, ctx_b, (depths, entries), _ =
    copy_loop ~into_merge_buffer:Copy ~src:ctx_a ~dst:ctx_b ()
  in
  same_ledger "merge-buffer fills" ~initial:ledger_m entries;
  Verdict.p_all "merge-buffer fills: every sampled depth is the initial one" depths ~f:(fun d ->
      d = depth_b);
  (* The last fill carries [values iterations]; a consumer compiled afterwards adds it in. *)
  let ctx_b = Context.set_values ctx_b tn [| 1.; 1.; 1. |] in
  let consumer = [%cd t =+ t.merge] in
  let consumer =
    { consumer with asgns = Ir.Assignments.Block_comment ("chain_consume", consumer.asgns) }
  in
  let ctx_b, consume = Context.compile ctx_b consumer IDX.empty in
  let ctx_b = Context.run ctx_b consume in
  Verdict.p "the consumer compiled after the fills reads the last one"
    (Poly.equal (Context.get_values ctx_b tn) (Array.map (values iterations) ~f:(fun v -> v +. 1.)));
  (* Refilled, the consumer's fill is superseded and forgotten; rerunning it is refused, naming
     it. *)
  let ctx_b = Context.copy ~into_merge_buffer:Copy ~src:ctx_a ~dst:ctx_b tn in
  Verdict.p "a consumer of a superseded fill is refused, naming the fill"
    (match Context.run ctx_b consume with
    | _ -> false
    | exception Failure msg -> String.is_substring msg ~substring:"that a later fill superseded");
  (* One release unit: releasing a copy's result releases its destination, and the reverse. *)
  let dead f =
    match f () with
    | _ -> false
    | exception Utils.User_error msg -> String.is_substring msg ~substring:"was released"
  in
  let result = Context.copy ~src:ctx_a ~dst:ctx_c tn in
  Context.release result;
  Verdict.p "releasing a copy's result releases its destination"
    (dead (fun () -> Context.get_values ctx_c tn));
  Context.release ctx_c;
  Verdict.p "releasing the destination again is harmless" true;
  let result = Context.copy ~src:ctx_a ~dst:ctx_b tn in
  Context.release ctx_b;
  Verdict.p "releasing the destination releases a copy's result"
    (dead (fun () -> Context.get_values result tn));
  Context.release ctx_a

let scenario_strict_copy_authorization () =
  printf "=== 7. Strict copy authorization, grant propagation, and sentinel negative control ===\n";
  Tensor.unsafe_reinitialize ();
  let%op t = [ 1.; 2.; 3. ] + [ 10.; 20.; 30. ] in
  let fwd = Tensor.consume_forward_code t in
  let tn = t.Tensor.value in
  let%op sentinel_src = [ 70.; 80.; 90. ] + [ 7.; 8.; 9. ] in
  let sentinel_comp =
    let c = [%cd t =: sentinel_src] in
    { c with embedded_nodes = Set.add c.embedded_nodes tn }
  in
  let sentinel_vals = [| 77.; 88.; 99. |] in
  (* 7a. Decisive negative control (same-backend on Context.auto AND cross-backend cc ->
     multidev_cc): an unauthorized Materialize-only computed source MUST raise before touching an
     independently rooted destination holding sentinel values, leaving the destination unchanged. *)
  let check_decisive ~tag ~make_src ~make_dst =
    Utils.with_stated_config
      [ ("strict_observation_requests", "true") ]
      (fun () ->
        let src_c, src_r =
          Context.compile ~name:("cc_unauth_src_" ^ tag) (make_src ()) fwd IDX.empty
            ~requests:[ (tn, Tn.Materialize) ]
        in
        let src = Context.run src_c src_r in
        let dst_c, dst_r =
          Context.compile ~name:("cc_sent_dst_" ^ tag) (make_dst ()) sentinel_comp IDX.empty
            ~requests:[ (tn, Tn.Materialize); (tn, Tn.Observe) ]
        in
        let dst = Context.run dst_c dst_r in
        Verdict.p_all2
          (tag ^ ": premise: destination holds distinct sentinel values")
          (Context.get_values dst tn) sentinel_vals ~f:Float.equal;
        let refused =
          match Context.copy ~src ~dst tn with
          | _ -> false
          | exception Utils.User_error msg ->
              String.is_substring msg ~substring:"strict_observation_requests"
        in
        Verdict.p
          (tag ^ ": strict copy from unauthorized Materialize-only source is refused")
          refused;
        Verdict.p_all2
          (tag ^ ": destination sentinel bytes are untouched after refused copy")
          (Context.get_values dst tn) sentinel_vals ~f:Float.equal)
  in
  check_decisive ~tag:"auto_same" ~make_src:Context.auto ~make_dst:Context.auto;
  check_decisive ~tag:"cross_cc_multi" ~make_src:Context.cpu ~make_dst:(fun () ->
      Context.cpu ~threads:2 ());
  (* 7b. Authorized transfers propagate grant to dst on fresh, overwrite (keeping lifecycle_depth),
     and cross-backend; BI.Copy merge fill grants nothing; permissive switch-off copy does NOT
     manufacture a grant. *)
  Utils.with_stated_config
    [ ("strict_observation_requests", "true") ]
    (fun () ->
      let src_c, src_r =
        Context.compile ~name:"cc_auth_src" (Context.auto ()) fwd IDX.empty
          ~requests:[ (tn, Tn.Materialize); (tn, Tn.Observe) ]
      in
      let src = Context.run src_c src_r in
      (* Fresh same-backend copy propagates grant. *)
      let fresh = Context.copy ~src ~dst:(Context.auto ()) tn in
      Verdict.p "strict authorized fresh copy grants destination readback"
        ((match Context.observability fresh tn with Context.Stored -> true | _ -> false)
        && Array.equal Float.equal (Context.get_values fresh tn) [| 11.; 22.; 33. |]);
      (* Overwrite into an unauthorized existing destination propagates grant & keeps depth. *)
      let unauth_dst_c, unauth_dst_r =
        Context.compile ~name:"cc_unauth_dst" (Context.auto ()) sentinel_comp IDX.empty
          ~requests:[ (tn, Tn.Materialize) ]
      in
      let unauth_dst = Context.run unauth_dst_c unauth_dst_r in
      let depth_before = Context.lifecycle_depth unauth_dst in
      Verdict.p "premise: unauthorized destination starts Not_observed"
        (match Context.observability unauth_dst tn with Context.Not_observed -> true | _ -> false);
      let overwritten = Context.copy ~src ~dst:unauth_dst tn in
      Verdict.p "strict authorized overwrite propagates grant and preserves lifecycle depth"
        (Context.lifecycle_depth overwritten = depth_before
        && (match Context.observability overwritten tn with Context.Stored -> true | _ -> false)
        && Array.equal Float.equal (Context.get_values overwritten tn) [| 11.; 22.; 33. |]);
      (* Cross-backend copy propagates grant. *)
      let cross_dst = Context.copy ~src ~dst:(Context.cpu ~threads:2 ()) tn in
      Verdict.p "strict authorized cross-backend copy grants destination readback"
        ((match Context.observability cross_dst tn with Context.Stored -> true | _ -> false)
        && Array.equal Float.equal (Context.get_values cross_dst tn) [| 11.; 22.; 33. |]);
      (* Merge-buffer fill (BI.Copy) grants nothing on dst. *)
      let merge_dst = Context.copy ~into_merge_buffer:Copy ~src ~dst:unauth_dst tn in
      Verdict.p "strict BI.Copy merge fill does not authorize destination node"
        (match Context.observability merge_dst tn with Context.Not_observed -> true | _ -> false));
  (* Permissive switch-off copy from an unauthorized source must NOT manufacture a grant when strict
     mode is later turned on. *)
  let unauth_src_c, unauth_src_r =
    Context.compile ~name:"cc_perm_src" (Context.cpu ()) fwd IDX.empty
      ~requests:[ (tn, Tn.Materialize) ]
  in
  let unauth_src = Context.run unauth_src_c unauth_src_r in
  let perm_dst_same, perm_dst_cross =
    Utils.with_stated_config
      [ ("strict_observation_requests", "false") ]
      (fun () ->
        ( Context.copy ~src:unauth_src ~dst:(Context.cpu ()) tn,
          Context.copy ~src:unauth_src ~dst:(Context.cpu ~threads:2 ()) tn ))
  in
  Utils.with_stated_config
    [ ("strict_observation_requests", "true") ]
    (fun () ->
      Verdict.p "permissive switch-off copy (same or cross-backend) manufactures no strict grant"
        (match
           (Context.observability perm_dst_same tn, Context.observability perm_dst_cross tn)
         with
        | Context.Not_observed, Context.Not_observed -> true
        | _ -> false))

let () =
  scenario_on_device ();
  scenario_host_init_fallback ();
  scenario_cross_backend ();
  scenario_merge_buffer ();
  scenario_copy_chain ();
  scenario_strict_copy_authorization ()
