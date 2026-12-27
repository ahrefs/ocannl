(* gh-ocannl-2452: [Ll_test.execute_with_census] (and [Ll_test.execute] / [optimize_and_execute]
   built on it) must read back only buffers stored in the context, never recompute a [Virtual] node
   on read, never return an externally seeded buffer for a [Virtual] node the routine never wrote,
   and never return unregistered-buffer [Host_init] data.

   Refusal controls beside positive controls, with discriminating producers:

   Virtual (Recomputable): raw [Context.get_values] recomputes the exact values, while
   [execute_with_census], [execute], [optimize_and_execute], and mixed [~read:[ out; v ]] refuse.

   Seeded Virtual: the upload creates a device buffer. [Context.observability] reports
   [Recomputable] and raw [Context.get_values] reads the computation.
   [Exact_sums.get_stored_values], [execute_with_census], and [execute] refuse. Explicit copies
   transfer the device buffer to the active backend or cc.

   Host_init: a node with registered host-init data and no context buffer is refused instead of
   handing back a copy of its host-init array. A virtual literal keeps its registered value.

   Local and unreadable Virtual: preserves [Context.get_values]'s [User_error] diagnostics
   ([Ll_test.refused_as_local] for a [Local] node, and the dependency path for a [Virtual] node
   reading [Local], including through a seeded virtual dependency).

   Computed outputs need observation before either seed or prefill can authorize readback.

   Positive controls: materialized [out], the same program re-optimized with [~materialized:[ v ]],
   and an empty [~read:[]] all succeed and match exact cell-by-cell expected values. *)

open Base
open Verdict.Claims
module L = Ll_test
module Tn = Ir.Tnode

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

let refusal_message f =
  try
    ignore (f ());
    None
  with Invalid_argument msg -> Some msg

let refused_with ~substrings f =
  (not (List.is_empty substrings))
  &&
  match refusal_message f with
  | None -> false
  | Some msg -> List.for_all substrings ~f:(fun s -> String.is_substring msg ~substring:s)

let user_error_with ~substrings f =
  (not (List.is_empty substrings))
  &&
  match f () with
  | _ -> false
  | exception Utils.User_error msg ->
      List.for_all substrings ~f:(fun s -> String.is_substring msg ~substring:s)

(* Pin heuristic virtualization settings while optimizing fixtures so ambient overrides (such as
   [OCANNL_VIRTUALIZE_MAX_INLINE_REDUCTION]) cannot flip the fixture placements before readback is
   exercised. *)
let with_pinned_virtualize_settings f =
  L.with_virtualize_settings
    {
      (L.virtualize_settings_snapshot ()) with
      max_visits = 2;
      max_inline_reduction = 16;
      max_inline_fanin = 8;
    }
    f

let n = 4
let node = L.node_factory ~first_id:2452000 ~dims:[| n |] ()
let xv = [| 10.; 20.; 30.; 40. |]
let v_expected = [| 11.; 22.; 33.; 44. |]
let out_expected = [| 22.; 44.; 66.; 88. |]

(* [v[i] = x[i] + (1 + i); out[i] = v[i] * 2]: every cell depends on both [x] and [i], stays clear
   of zero and [L.sentinel], and is exact in f32. *)
let make_program ~suffix =
  let x = node ("les_x_" ^ suffix) in
  let v = node ("les_v_" ^ suffix) in
  let out = node ("les_out_" ^ suffix) in
  let i1 = L.sym () in
  let i2 = L.sym () in
  let llc =
    L.seq
      (L.loop ~upto:(n - 1) i1
         (L.set_at v (L.iter i1) (L.add (L.get x [| L.iter i1 |]) (L.tick i1))))
      (L.loop ~upto:(n - 1) i2
         (L.set_at out (L.iter i2) (L.mul (L.get v [| L.iter i2 |]) (L.c 2.))))
  in
  (x, v, out, llc)

(* A node placed [Local] by the pipeline plus a [Virtual] node reading it: a reduction of extent 20
   exceeds the pinned [max_inline_reduction] (16), forcing [Never_virtual], and unobservable small
   storage resolves to [Local] at backend compile; [v_loc] stays [Virtual] and inherits
   [Unobservable_local] with a two-node dependency path. *)
let make_local_program () =
  let loc = node "les_loc" in
  let v_loc = node "les_v_loc" in
  let out = node "les_loc_out" in
  let i1 = L.sym () in
  let r = L.sym () in
  let i2 = L.sym () in
  let i3 = L.sym () in
  let llc =
    L.seq
      (L.loop ~upto:(n - 1) i1
         (L.seq
            (L.set_at loc (L.iter i1) (L.c 0.))
            (L.loop ~upto:19 r
               (L.set_at loc (L.iter i1)
                  (L.add (L.get loc [| L.iter i1 |]) (L.add (L.tick i1) (L.embed r)))))))
      (L.seq
         (L.loop ~upto:(n - 1) i2
            (L.set_at v_loc (L.iter i2) (L.add (L.get loc [| L.iter i2 |]) (L.c 1.))))
         (L.loop ~upto:(n - 1) i3 (L.set_at out (L.iter i3) (L.get v_loc [| L.iter i3 |]))))
  in
  (loc, v_loc, out, llc)

let () =
  (* --- Virtual (Recomputable) refusal control --- *)
  let requests x out = (x, Tn.Materialize) :: L.stored out in
  let x, v, out, llc = make_program ~suffix:"virt" in
  let o =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests:((v, Tn.Observe) :: requests x out) ~name:"les_virt" llc)
  in
  p "the optimizer leaves v virtual" (L.known_virtual o v);
  let raw_ctx = L.run ~ctx:(Context.auto ()) ~name:"les_virt_raw" o ~seed:[ (x, xv) ] in
  p "raw Context.observability classifies the unseeded virtual node as Recomputable"
    (match Context.observability raw_ctx v with Context.Recomputable -> true | _ -> false);
  p_all2 "raw Context.get_values recomputes the virtual node to its exact values"
    (Context.get_values raw_ctx v) v_expected ~f:Float.equal;
  p "execute_with_census refuses reading a Virtual (Recomputable) node"
    (refused_with ~substrings:[ "Ll_test.execute_with_census"; "Virtual"; "recomputable" ]
       (fun () ->
         L.execute_with_census ~ctx:(Context.auto ()) ~name:"les_virt_census" o
           ~seed:[ (x, xv) ]
           ~read:[ v ]));
  p "execute refuses reading a Virtual (Recomputable) node"
    (refused_with ~substrings:[ "Ll_test.execute_with_census"; "Virtual" ] (fun () ->
         L.execute ~ctx:(Context.auto ()) ~name:"les_virt_exec" o ~seed:[ (x, xv) ] ~read:[ v ]));
  p "optimize_and_execute refuses reading a Virtual (Recomputable) node"
    (refused_with ~substrings:[ "Ll_test.execute_with_census"; "Virtual" ] (fun () ->
         with_pinned_virtualize_settings (fun () ->
             let x2, v2, out2, llc2 = make_program ~suffix:"opt_exec" in
             L.optimize_and_execute
               ~requests:((v2, Tn.Observe) :: requests x2 out2)
               ~ctx:(Context.auto ()) ~name:"les_virt_opt_exec" llc2
               ~seed:[ (x2, xv) ]
               ~read:[ v2 ])));
  p "execute_with_census refuses when any node in ~read is Virtual alongside a stored node"
    (refused_with ~substrings:[ "Ll_test.execute_with_census"; "Virtual" ] (fun () ->
         L.execute_with_census ~ctx:(Context.auto ()) ~name:"les_virt_mixed" o
           ~seed:[ (x, xv) ]
           ~read:[ out; v ]));

  (* --- Seeded Virtual refusal control --- *)
  let unobserved =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests:(requests x out) ~name:"les_seeded" llc)
  in
  let seeded_ctx =
    L.run ~ctx:(Context.auto ()) ~name:"les_seeded_raw" unobserved ~seed:[ (x, xv); (v, L.blank n) ]
  in
  p "the seeded virtual node has a device buffer" (Context.mem seeded_ctx v);
  p "Context.observability still classifies the seeded virtual node as Recomputable"
    (match Context.observability seeded_ctx v with Context.Recomputable -> true | _ -> false);
  p_all2 "raw Context.get_values recomputes the seeded virtual node to its exact values"
    (Context.get_values seeded_ctx v) v_expected ~f:Float.equal;
  let copy_to dst = Context.get_values (Context.copy ~src:seeded_ctx ~dst v) v in
  p_all2 "Context.copy to the active backend transfers the seeded buffer"
    (copy_to (Context.auto ()))
    (L.blank n) ~f:Float.equal;
  p_all2 "Context.copy to cc transfers the seeded buffer"
    (copy_to (Context.cpu ()))
    (L.blank n) ~f:Float.equal;
  p "Exact_sums.get_stored_values refuses a seeded Virtual node"
    (match Exact_sums.get_stored_values seeded_ctx v with
    | _ -> false
    | exception Failure msg ->
        String.is_prefix msg ~prefix:"premise reference has no stored value for ");
  p "execute_with_census refuses reading a seeded Virtual node"
    (refused_with ~substrings:[ "Ll_test.execute_with_census"; "Virtual" ] (fun () ->
         L.execute_with_census ~ctx:(Context.auto ()) ~name:"les_seeded_census" o
           ~seed:[ (x, xv); (v, L.blank n) ]
           ~read:[ v ]));
  p "execute refuses reading a seeded Virtual node"
    (refused_with ~substrings:[ "Ll_test.execute_with_census"; "Virtual" ] (fun () ->
         L.execute ~ctx:(Context.auto ()) ~name:"les_seeded_exec" o
           ~seed:[ (x, xv); (v, L.blank n) ]
           ~read:[ v ]));

  (* --- Host_init refusal control --- *)
  let host_only = node "les_host_only" in
  let host_values = [| 101.; 102.; 103.; 104. |] in
  let nd =
    Ir.Ndarray.create_array ~debug:"les_host_only" Ir.Ops.single ~dims:[| n |] ~padding:None
  in
  Ir.Ndarray.set_flat_values nd host_values;
  Ir.Host_inits.register host_only (lazy nd);
  p "raw Context.observability classifies an uncompiled host-init node as Host_init"
    (match Context.observability raw_ctx host_only with Context.Host_init -> true | _ -> false);
  p_all2 "raw Context.get_values on a Host_init node returns its host-init array"
    (Context.get_values raw_ctx host_only)
    host_values ~f:Float.equal;
  p "execute_with_census refuses reading a Host_init node with no stored buffer"
    (refused_with ~substrings:[ "Ll_test.execute_with_census"; "host-init" ] (fun () ->
         L.execute_with_census ~ctx:(Context.auto ()) ~name:"les_host_census" o
           ~seed:[ (x, xv) ]
           ~read:[ host_only ]));
  let virtual_context ~name tn =
    fst
      (Context.compile ~name ~requests:(L.inlined tn) (Context.auto ()) Ir.Assignments.empty_comp
         Ir.Indexing.Empty)
  in
  let raw_ctx = virtual_context ~name:"les_host_virtual" host_only in
  p "an uncompiled Virtual node with only mutable host-init data is Not_computed"
    (match Context.observability raw_ctx host_only with Context.Not_computed -> true | _ -> false);
  let host_only = node ~kind:(Literal_constant { persistent = true }) "les_virtual_literal" in
  Ir.Host_inits.register host_only (lazy nd);
  let raw_ctx = virtual_context ~name:"les_literal_virtual" host_only in
  p "an uncompiled Virtual literal is Host_init"
    (Tn.Placements.known_virtual (Context.placements raw_ctx) host_only
    && match Context.observability raw_ctx host_only with Context.Host_init -> true | _ -> false);
  p "reading the Virtual literal recovers its registered cells"
    (match Context.get_values raw_ctx host_only with
    | values -> Array.equal Float.equal values host_values
    | exception Utils.User_error _ -> false);

  (* --- Local and unreadable-Virtual refusal controls: keep Context.get_values's User_error --- *)
  let loc, v_loc, loc_out, loc_llc = make_local_program () in
  let o_loc =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~materialized:[ loc_out ] ~name:"les_local" loc_llc)
  in
  let loc_ctx = L.run ~ctx:(Context.auto ()) ~name:"les_local_raw" o_loc ~seed:[] in
  p "the reduction intermediate is finalized Local" (L.linked_local loc_ctx loc);
  p "the virtual reader of the Local intermediate stays Virtual" (L.known_virtual o_loc v_loc);
  p "raw Context.observability classifies the intermediate as Unobservable_local"
    (match Context.observability loc_ctx loc with
    | Context.Unobservable_local _ -> true
    | _ -> false);
  p "raw Context.observability classifies the virtual reader as Unobservable_local with path"
    (match Context.observability loc_ctx v_loc with
    | Context.Unobservable_local [ _; _ ] -> true
    | _ -> false);
  p "execute preserves refused_as_local for a Local node"
    (L.refused_as_local (fun () ->
         L.execute ~ctx:(Context.auto ()) ~name:"les_local_exec" o_loc ~seed:[] ~read:[ loc ]));
  p "execute preserves User_error dependency path for an unreadable Virtual node reading Local"
    (user_error_with ~substrings:[ "les_v_loc ->"; "les_loc"; "placed Local" ] (fun () ->
         L.execute ~ctx:(Context.auto ()) ~name:"les_v_local_exec" o_loc ~seed:[] ~read:[ v_loc ]));

  (* Model the ordinary [Get] that a shared-loop capture can retain (gh-ocannl-2493). Build a
     derived optimized record with the synthetic stored computation and run it to hold the replay
     shape fixed for the query. *)
  let v_reader = node "les_v_reader" in
  let i = L.sym () in
  let component =
    L.loop ~upto:(n - 1) i (L.set_at v_reader (L.iter i) (L.get v_loc [| L.iter i |]))
  in
  let o_loc_reader =
    let octx = L.admit ~requests:(L.inlined v_reader) o_loc.Ir.Low_level.optimize_ctx in
    {
      o_loc with
      Ir.Low_level.optimize_ctx =
        {
          octx with
          computations = Map.set octx.computations ~key:v_reader ~data:[ (None, component) ];
        };
    }
  in
  let loc_reader_ctx =
    L.run ~ctx:(Context.auto ()) ~name:"les_local_reader" o_loc_reader ~seed:[]
  in
  let has_local_path ctx =
    match Context.observability ctx v_reader with
    | Context.Unobservable_local path -> List.equal Tn.equal path [ v_reader; v_loc; loc ]
    | _ -> false
  in
  p "the reader retains a virtual dependency that reads Local" (has_local_path loc_reader_ctx);
  let loc_seeded = Context.set_values loc_reader_ctx v_loc (L.blank n) in
  p "a seeded virtual dependency keeps the path to Local"
    (Context.mem loc_seeded v_loc && has_local_path loc_seeded);

  (* Keep the buffers alive in the parent. The root's write ledger then sees even uploads made by a
     child that is released on refusal. *)
  let check_unobserved suffix ~seed_output =
    let name = "les_missing_" ^ suffix in
    let x = node ~zero_valid:true ("les_input_" ^ suffix) in
    let out = node ~zero_valid:true ("les_out_" ^ suffix) in
    let parent = name ^ "_parent" in
    let dst = node (parent ^ "_dst") in
    let i = L.sym () in
    let read tn = L.get tn [| L.iter i |] in
    let reader =
      L.optimize ~materialized:[ x; out; dst ] ~name:parent
        (L.loop ~upto:(n - 1) i (L.set_at dst (L.iter i) (L.add (read x) (read out))))
    in
    let ctx = L.run ~ctx:(Context.auto ()) ~name:parent reader ~seed:[] in
    let o =
      L.optimize ~materialized:[ x; out ] ~name
        (L.loop ~upto:(n - 1) i (L.set_at out (L.iter i) (L.add (read x) (L.tick i))))
    in
    let untouched tn = Context.mem ctx tn && not (Context.buffer_written ctx tn) in
    let seed = if seed_output then [ (x, xv); (out, L.blank n) ] else [ (x, xv) ] in
    let refused =
      refused_with
        ~substrings:[ name; "les_out_" ^ suffix; "Ll_test.stored"; "Observe" ]
        (fun () -> L.execute ~ctx ~name o ~seed ~read:[ x; out ])
    in
    p
      ("the " ^ suffix ^ " output without Observe is refused before any upload")
      (refused && untouched x && untouched out);
    Context.release ctx
  in
  check_unobserved "seeded" ~seed_output:true;
  check_unobserved "prefilled" ~seed_output:false;

  (* --- Positive controls: stored readbacks succeed --- *)
  let got_input =
    L.execute ~ctx:(Context.auto ()) ~name:"les_upload_only" o ~seed:[ (x, xv) ] ~read:[ x ]
  in
  p_all2 "an uploaded input needs no Observe" (List.hd_exn got_input) xv ~f:Float.equal;
  let acc = node "les_acc" in
  let i = L.sym () in
  let update =
    L.loop ~upto:(n - 1) i (L.set_at acc (L.iter i) (L.add (L.get acc [| L.iter i |]) (L.tick i)))
  in
  let _, got_acc =
    L.optimize_and_execute ~requests:(L.stored acc) ~ctx:(Context.auto ()) ~name:"les_update" update
      ~seed:[ (acc, xv) ]
      ~read:[ acc ]
  in
  p_all2 "an observed read-before-write output returns the update" (List.hd_exn got_acc) v_expected
    ~f:Float.equal;
  let got_out, _census =
    L.execute_with_census ~ctx:(Context.auto ()) ~name:"les_ok_out" o
      ~seed:[ (x, xv) ]
      ~read:[ out ]
  in
  p_all2 "reading the materialized output of the virtualized program succeeds" (List.hd_exn got_out)
    out_expected ~f:Float.equal;
  p_all2 "Exact_sums.get_stored_values reads the materialized output of the seeded program"
    (Exact_sums.get_stored_values seeded_ctx out)
    out_expected ~f:Float.equal;
  let xm, vm, outm, llcm = make_program ~suffix:"mat" in
  let o_mat =
    with_pinned_virtualize_settings (fun () ->
        L.optimize
          ~requests:((vm, Tn.Observe) :: requests xm outm)
          ~materialized:[ vm ] ~name:"les_ok_mat" llcm)
  in
  p "re-optimizing with ~materialized:[ v ] leaves v non-virtual" (not (L.known_virtual o_mat vm));
  let got_mat, _census =
    L.execute_with_census ~ctx:(Context.auto ()) ~name:"les_ok_mat" o_mat
      ~seed:[ (xm, xv) ]
      ~read:[ vm; outm ]
  in
  let got_v, got_outm = match got_mat with [ gv; go ] -> (gv, go) | _ -> assert false in
  p_all2 "materialized v reads back its exact computed values" got_v v_expected ~f:Float.equal;
  p_all2 "materialized out reads back its exact computed values" got_outm out_expected
    ~f:Float.equal;
  let got_empty, _census =
    L.execute_with_census ~ctx:(Context.auto ()) ~name:"les_ok_empty" o ~seed:[ (x, xv) ] ~read:[]
  in
  p "an empty ~read list succeeds" (match got_empty with [] -> true | _ :: _ -> false);

  (* --- Authorization on detached Virtual buffers --- *)
  ((* Host-seeded detached Virtual buffer (seeded via Context.set_values) is authorized and
      transfers cleanly on both same-backend and cross-backend routes. *)
   let copy_seeded dst =
     let copied = Context.copy ~src:seeded_ctx ~dst v in
     (Context.observability copied v, Context.get_values copied v)
   in
   let obs_auto, vals_auto = copy_seeded (Context.auto ()) in
   let obs_cc, vals_cc = copy_seeded (Context.cpu ()) in
   p "host-seeded detached Virtual buffer transfers on active backend"
     ((match obs_auto with Context.Stored -> true | _ -> false)
     && Array.equal Float.equal vals_auto (L.blank n));
   p "host-seeded detached Virtual buffer transfers to cc"
     ((match obs_cc with Context.Stored -> true | _ -> false)
     && Array.equal Float.equal vals_cc (L.blank n)));
  (* A restore supplies real bytes without authorizing the detached Virtual buffer. *)
  let xu, vu, outu, llcu = make_program ~suffix:"unauth_det" in
  let o_u_mat =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests:(requests xu outu) ~materialized:[ vu ] ~name:"les_unauth_src" llcu)
  in
  (* Link and run directly so [vu] is NOT prefilled via [Context.set_values] (which would
     legitimately authorize [vu] as a host upload). *)
  let unauth_src =
    let ctx, r = L.link ~ctx:(Context.auto ()) ~name:"les_unauth_src" o_u_mat in
    let ctx = Context.set_values ctx xu xv in
    Context.run ctx r
  in
  let o_u_virt =
    with_pinned_virtualize_settings (fun () ->
        L.optimize ~requests:(requests xu outu) ~name:"les_unauth_virt" llcu)
  in
  let unauth_virt_ctx =
    let ctx, r = L.link ~ctx:(Context.auto ()) ~name:"les_unauth_virt" o_u_virt in
    let ctx = Context.set_values ctx xu xv in
    Context.run ctx r
  in
  let unauth_detached =
    Context.restore_for_autotune unauth_virt_ctx vu (Context.snapshot_for_autotune unauth_src vu)
  in
  p "premise: unauthorized detached Virtual buffer exists in context"
    (Tn.Placements.known_virtual (Context.placements unauth_detached) vu
    && Context.mem unauth_detached vu
    && match Context.observability unauth_detached vu with Not_observed -> true | _ -> false);
  (let check_refused tag make_dst =
     let dst = make_dst () in
     let before = Ir.Alloc_census.snapshot () in
     let refused =
       match Context.copy ~src:unauth_detached ~dst vu with
       | _ -> false
       | exception Utils.User_error msg ->
           String.is_substring msg ~substring:(Tn.requests_phrase [ Observe ])
     in
     let after = Ir.Alloc_census.snapshot () in
     p
       ("unauthorized detached Virtual buffer copy is refused (" ^ tag ^ ") before dst allocation")
       (refused && before.working_pools_allocated = after.working_pools_allocated)
   in
   check_refused "active" Context.auto;
   check_refused "cc" Context.cpu;
   check_refused "multidev_cc" (fun () -> Context.cpu ~threads:2 ()));
  Stdio.eprintf "ll_test_execute_stored: backend %s (not part of the golden)\n%!" backend_name
