(* gh-ocannl-1323: only an op's deliberate precondition refusal is a declined candidate.

   [Schedule.apply_classified] used to turn every [Invalid_argument] escaping schedule application
   into a typed [Illegal_schedule], so a genuine transform bug (an array bound, a [List.zip_exn])
   was skipped by the tuner as one more decline. The ops now return typed refusals at their own
   sites ([Schedule.refuse]), the classified path passes those through and nothing else, and the
   public [Schedule.apply] renders the refusal as the [Invalid_argument] its direct callers have
   always seen. This test pins the three readings at the boundary a search classifies through,
   [Schedule_outcome.protect], under both strictness settings: a [Fuse_epilogue] refusal is a
   classified decline; a plain [Invalid_argument] a transform raises (injected through
   [Schedule.with_transform_fault], since a real bug has no stable trigger) is fatal when strict and
   an [Unclassified] decline only when permissive; and the injection leaves the public surface's
   exception unchanged. These application checks use pure IR.

   gh-ocannl-1390: the same three readings one level up, at the sketch builder
   ([Autotune.sketch_schedule]), which used to convert every [Invalid_argument] escaping it into an
   [Illegal_schedule "Autotune.sketch"] decline. A builder precondition (a conv sketch on code with
   no conv site) refuses typed, with that very cause; an [Invalid_argument] the builder raises
   (injected through [Autotune.with_sketch_builder_fault]) escapes untyped -- fatal when strict, an
   [Unclassified] decline only when permissive. Building is pure too.

   gh-ocannl-3045: the default schedule checks enter the cc backend's compile path. The injected
   refusal stops compilation before rendering. *)

open Base
open Verdict.Claims
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Outcome = Ir.Schedule_outcome

let node = Ll_test.node_factory ~first_id:1_323_000_000 ~dims:[| 4 |] ()

(* acc[i] += a[i, k] * b[k], and nothing after it: a reduction with no elementwise tail, so
   [Fuse_epilogue] on [acc] is refused by its own precondition ("no statement follows the
   reduction"). *)
let program () =
  let open Ll_test in
  let a = node ~dims:[| 4; 4 |] "a" and b = node "b" and acc = node "acc" in
  let i = sym () and k = sym () in
  let body =
    set acc
      [| iter i |]
      (add (get acc [| iter i |]) (mul (get a [| iter i; iter k |]) (get b [| iter k |])))
  in
  let llc = seq (zero acc) (loop_n i 4 (loop_n k 4 body)) in
  ( optimize
      ~requests:[ (a, Materialize); (b, Materialize); (acc, Materialize) ]
      ~name:"refusal_classification" llc,
    acc,
    i )

let classify ~strict f =
  Outcome.protect ~strict
    ~classify_backend:(fun _ _ -> None)
    ~provenance:Outcome.Candidate ~phase:Outcome.Transform f

let injected = "injected transform bug (gh-ocannl-1323)"
let fault (_ : Sched.optop) = invalid_arg injected

let () =
  let opt, acc, i = program () in
  let refused = [ Sched.Fuse_epilogue { target = acc; shared = false } ] in
  (* Applies cleanly, so the only failure in the injected legs is the injection. *)
  let benign = [ Sched.Retype { axis = i; ty = LL.Serial } ] in
  let refusal_prefix = "Schedule.Fuse_epilogue: " in
  let refusal_detail =
    match Sched.apply_classified refused opt with
    | Ok (_ : LL.optimized) -> None
    | Error (Outcome.Illegal_schedule { check; detail }) when String.equal check "Schedule.apply" ->
        Some detail
    | Error cause -> failwith ("unexpected refusal cause: " ^ Outcome.detail_of_cause cause)
  in
  p "the Fuse_epilogue precondition refusal is raised typed, as Illegal_schedule at Transform"
    (Option.exists refusal_detail ~f:(String.is_prefix ~prefix:refusal_prefix));
  List.iter [ true; false ] ~f:(fun strict ->
      pf "strict=%b: the refusal reads as a classified decline carrying the refusal" strict
        (match
           classify ~strict (fun () ->
               Sched.or_raise_transform (Sched.apply_classified refused opt))
         with
        | Error
            (Outcome.Classified
               { phase = Outcome.Transform; cause = Outcome.Illegal_schedule { detail; _ }; _ }) ->
            Option.equal String.equal (Some detail) refusal_detail
        | Ok _ | Error _ -> false));
  p "the public Schedule.apply renders the same refusal as Invalid_argument"
    (match Sched.apply refused opt with
    | (_ : LL.optimized) -> false
    | exception Invalid_argument detail -> Option.equal String.equal (Some detail) refusal_detail);
  let applies () =
    match Sched.apply_classified benign opt with Ok (_ : LL.optimized) -> true | Error _ -> false
  in
  p "the benign schedule applies without the injection" (applies ());
  p "an injected Invalid_argument escapes apply_classified untyped"
    (Sched.with_transform_fault fault (fun () ->
         match Sched.apply_classified benign opt with
         | Ok (_ : LL.optimized) | Error _ -> false
         | exception Invalid_argument detail -> String.equal detail injected));
  p "strict: an untyped transform exception is fatal, its own exception and no cause"
    (Sched.with_transform_fault fault (fun () ->
         match
           classify ~strict:true (fun () ->
               Sched.or_raise_transform (Sched.apply_classified benign opt))
         with
         | Error (Outcome.Fatal { exn = Invalid_argument detail; cause = None; phase; _ }) ->
             String.equal detail injected && Outcome.equal_phase phase Outcome.Transform
         | Ok _ | Error _ -> false));
  p "permissive: the same exception is contained as Unclassified, never as Illegal_schedule"
    (Sched.with_transform_fault fault (fun () ->
         match
           classify ~strict:false (fun () ->
               Sched.or_raise_transform (Sched.apply_classified benign opt))
         with
         | Error
             (Outcome.Classified
                { cause = Outcome.Unclassified { exn_constructor = "Invalid_argument"; _ }; _ }) ->
             true
         | Ok _ | Error _ -> false));
  p "the public Schedule.apply still raises the injected Invalid_argument itself"
    (Sched.with_transform_fault fault (fun () ->
         match Sched.apply benign opt with
         | (_ : LL.optimized) -> false
         | exception Invalid_argument detail -> String.equal detail injected));
  p "the fault seam is scoped: it is gone once with_transform_fault returns" (applies ())

(* A conv sketch's parameters: on [program]'s reduction, which is no convolution, the builder's site
   precondition refuses. *)
let conv_params : Autotune.sketch_params =
  {
    sk_gpu = false;
    sk_mma = true;
    sk_simd = 0;
    sk_warps = 1;
    sk_bm = 0;
    sk_bn = 0;
    sk_bk = 0;
    sk_tm = 0;
    sk_tn = 0;
    sk_hoist = false;
    sk_grid = false;
    sk_pack_rest = false;
    sk_conv = true;
    sk_epilogue = false;
    sk_batch_grid = false;
    sk_batch_inner = false;
    sk_coalesce = None;
    sk_swizzle = None;
    sk_depth = 1;
    sk_pack_prec = None;
    sk_tile = None;
    sk_no_bank_pad = false;
  }

let builder_injected = "injected sketch-builder bug (gh-ocannl-1390)"
let builder_fault (_ : Autotune.sketch_params) = invalid_arg builder_injected

let () =
  let opt, _, _ = program () in
  let build () = Autotune.sketch_schedule ~accum_prec:Fn.id ~p:conv_params opt in
  let build_exn () = Sched.or_raise_transform (build ()) in
  let refusal () =
    match build () with
    | Ok (_ : Sched.schedule) -> None
    | Error (Outcome.Illegal_schedule { check; detail }) when String.equal check "Autotune.sketch"
      ->
        Some detail
    | Error cause -> failwith ("unexpected refusal cause: " ^ Outcome.detail_of_cause cause)
  in
  let builder_detail = refusal () in
  p "the builder's no-conv-site precondition refuses typed, as Illegal_schedule \"Autotune.sketch\""
    (Option.exists builder_detail ~f:(String.is_substring ~substring:"no convolution site"));
  List.iter [ true; false ] ~f:(fun strict ->
      pf "strict=%b: the builder refusal reads as a classified decline carrying the refusal" strict
        (match classify ~strict build_exn with
        | Error
            (Outcome.Classified
               { phase = Outcome.Transform; cause = Outcome.Illegal_schedule { detail; _ }; _ }) ->
            Option.equal String.equal (Some detail) builder_detail
        | Ok _ | Error _ -> false));
  p "an injected Invalid_argument escapes the builder untyped"
    (Autotune.with_sketch_builder_fault builder_fault (fun () ->
         match build () with
         | Ok (_ : Sched.schedule) | Error _ -> false
         | exception Invalid_argument detail -> String.equal detail builder_injected
         | exception (_ : exn) -> false));
  p "strict: an untyped builder exception is fatal, its own exception and no cause"
    (Autotune.with_sketch_builder_fault builder_fault (fun () ->
         match classify ~strict:true build_exn with
         | Error (Outcome.Fatal { exn = Invalid_argument detail; cause = None; phase; _ }) ->
             String.equal detail builder_injected && Outcome.equal_phase phase Outcome.Transform
         | Ok _ | Error _ -> false));
  p "permissive: the same exception is contained as Unclassified, never as Illegal_schedule"
    (Autotune.with_sketch_builder_fault builder_fault (fun () ->
         match classify ~strict:false build_exn with
         | Error
             (Outcome.Classified
                { cause = Outcome.Unclassified { exn_constructor = "Invalid_argument"; _ }; _ }) ->
             true
         | Ok _ | Error _ -> false));
  p "the builder fault seam is scoped: the typed refusal is back once it returns"
    (Option.equal String.equal (refusal ()) builder_detail)

(* gh-ocannl-2031: retain the dead loop at the post-lowering schedule seam, so simplification cannot
   erase the reproducer before Unroll sees it. Both an ordinary store and a mintable accumulation
   must disappear, including all reads and writes. *)
let () =
  let open Ll_test in
  let acc = node "dead_unroll_acc" in
  let idcs = [| fixed 0 |] in
  let store = set acc idcs (c 7.) in
  let update = set acc idcs (add (get acc idcs) (c 1.)) in
  let axis = sym () in
  let live = loop_n axis 2 update in
  let opt =
    optimize_scoped ~requests:[ (acc, Materialize) ] ~name:"mintable_unroll" ~raw:store live
  in
  let result =
    Sched.or_raise_transform
      (Sched.apply_classified [ Sched.Unroll { axis; materialize = true } ] opt)
  in
  p "the live accumulation control mints a schedule accumulator scope"
    (match result.LL.llc with
    | LL.Set { llsc = LL.Local_scope { mint = LL.Schedule_minted; _ }; _ } -> true
    | _ -> false);
  List.iter
    [ ("store", store); ("accumulation", update) ]
    ~f:(fun (kind, body) ->
      List.iter
        [ (5, 3); (5, 4); (0, -2); (Int.max_value, Int.min_value) ]
        ~f:(fun (from_, upto) ->
          let axis = sym () in
          let dead = loop ~from_ ~upto axis body in
          let opt =
            optimize_scoped ~requests:[ (acc, Materialize) ] ~name:"dead_unroll" ~raw:store dead
          in
          pf "%s [%d..%d]: materializing Unroll removes the dead body entirely" kind from_ upto
            (match Sched.apply_classified [ Sched.Unroll { axis; materialize = true } ] opt with
            | Ok result -> ( match result.LL.llc with LL.Noop -> true | _ -> false)
            | Error _ -> false)));
  let axis = sym () in
  let live = loop ~from_:2 ~upto:2 axis store in
  let opt =
    optimize_scoped ~requests:[ (acc, Materialize) ] ~name:"singleton_unroll" ~raw:store live
  in
  let result =
    Sched.or_raise_transform
      (Sched.apply_classified [ Sched.Unroll { axis; materialize = true } ] opt)
  in
  p "materializing Unroll retains a singleton loop's store"
    (match result.LL.llc with LL.Set _ -> true | _ -> false);
  List.iter
    [ (0, Int.max_value); (Int.min_value, 0) ]
    ~f:(fun (from_, upto) ->
      let axis = sym () in
      let live = loop ~from_ ~upto axis store in
      let opt =
        optimize_scoped ~requests:[ (acc, Materialize) ] ~name:"oversized_unroll" ~raw:store live
      in
      pf "live [%d..%d]: an unrepresentable trip count refuses typed" from_ upto
        (match Sched.apply_classified [ Sched.Unroll { axis; materialize = true } ] opt with
        | Ok _ -> false
        | Error (Outcome.Illegal_schedule _) -> true
        | Error _ -> false))

(* gh-ocannl-2099: a live range the integer type CAN represent may still ask for more copies than a
   process can build. Materializing Unroll refuses past [Sched.max_unroll_copies], typed and before
   building any copy. At the cap it materializes every copy (each stores a distinct constant, so
   simplification cannot merge them); one past the cap, and at a trip count of [max_int] itself, it
   refuses. "Before building" is checked as allocation: a refusal that came after the copies would
   allocate at least what materializing the cap does. The [max_int] case runs last: on a tree
   without the budget it does not refuse, it builds copies until the process dies. *)
let () =
  let open Ll_test in
  let cap = Sched.max_unroll_copies in
  let acc = node "budget_unroll_acc" in
  let idcs = [| fixed 0 |] in
  let store = set acc idcs (c 7.) in
  let unroll ~from_ ~upto =
    let axis = sym () in
    let live = loop ~from_ ~upto axis (set acc idcs (tick axis)) in
    let opt =
      optimize_scoped ~requests:[ (acc, Materialize) ] ~name:"budget_unroll" ~raw:store live
    in
    let before = Stdlib.Gc.minor_words () in
    let result =
      match Sched.apply_classified [ Sched.Unroll { axis; materialize = true } ] opt with
      | Ok result -> Ok result.LL.llc
      | Error (Outcome.Illegal_schedule { detail; _ }) -> Error detail
      | Error cause ->
          failwith ("unexpected non-Illegal_schedule refusal: " ^ Outcome.detail_of_cause cause)
    in
    (result, Stdlib.Gc.minor_words () -. before)
  in
  let sets llc =
    let n = ref 0 in
    walk ~on_set:(fun _ -> Int.incr n) llc;
    !n
  in
  let budget_refusal = function
    | Ok _ -> false
    | Error detail -> String.is_substring detail ~substring:"materialization budget"
  in
  let at_cap, at_cap_words = unroll ~from_:0 ~upto:(cap - 1) in
  pf "[0..%d]: at the budget, materializing Unroll builds all %d copies" (cap - 1) cap
    (match at_cap with Ok llc -> sets llc = cap | Error _ -> false);
  let shifted, _ = unroll ~from_:(Int.max_value - cap + 1) ~upto:Int.max_value in
  p "[max_int-cap+1..max_int]: a budget-sized range ending at max_int materializes too"
    (match shifted with Ok llc -> sets llc = cap | Error _ -> false);
  List.iter
    [ ("cap + 1", 0, cap); ("cap + 1, offset", -7, cap - 7) ]
    ~f:(fun (what, from_, upto) ->
      let over, over_words = unroll ~from_ ~upto in
      pf "%s [%d..%d]: refused typed as over the materialization budget" what from_ upto
        (budget_refusal over);
      pf "%s: the refusal allocates less than materializing the cap does" what
        Float.(over_words < at_cap_words));
  let huge, huge_words = unroll ~from_:0 ~upto:(Int.max_value - 1) in
  p "[0..max_int-1]: a trip count of max_int is refused typed as over the budget"
    (budget_refusal huge);
  p "[0..max_int-1]: the refusal allocates less than materializing the cap does"
    Float.(huge_words < at_cap_words)

(* The range fill pays the CPU Grid threshold pinned by the rule. Context classifies both returned
   and raised causes, so only the direct backend call distinguishes the two paths. *)
let () =
  let module Backend = Context.Backends.Cc_b in
  let array = node "default_refusal" in
  let comp =
    Assignments.(
      to_comp
        (Leaf
           (Fetch { array; fetch_op = Range_over_offsets; dims = lazy (Ir.Tnode.dims_array array) })))
  in
  let comp = Assignments.with_requests [ (array, Materialize) ] comp in
  let ctx = Context.cpu () in
  let lowering =
    Comp_lowering.lower
      (module Backend)
      (Backend.empty_optimize_ctx ()) ~name:"default_backend" Ir.Indexing.Empty comp
  in
  let detail = "injected default schedule refusal" in
  let cause = Outcome.Illegal_schedule { check = "default"; detail } in
  Sched.with_transform_fault (fun _ -> Error cause) @@ fun () ->
  claim "compile_outcome classifies the default refusal at Transform"
    (match
       Context.compile_outcome ~name:"default_outcome" ~provenance:User_schedule ctx comp
         Ir.Indexing.Empty
     with
    | Error (Classified failure) ->
        Outcome.equal_classified_cause failure
          { phase = Transform; cause; execution_effect = No_device_writes }
    | _ -> false);
  claim "compile raises Invalid_argument with the default refusal detail"
    (match Context.compile ~name:"default_raising" ctx comp Ir.Indexing.Empty with
    | exception Invalid_argument message -> String.equal message detail
    | _ -> false);
  claim "compile_lowered returns the default refusal without raising"
    (match Backend.compile_lowered lowering with
    | Error actual -> Outcome.equal_cause actual cause
    | Ok _ | (exception Outcome.Cause_at _) -> false)
