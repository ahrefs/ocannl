(* gh-ocannl-489 liveness-based buffer aliasing (the memory planner):

   1. Unit checks of the pure arena planner [Backends.plan_arena_offsets]: liveness-disjoint
   same-precision items share bytes; overlapping spans, cross-precision pairs and always-live items
   never do; layouts over the cap fall back (return [None]).

   1b. Unit checks of [Low_level.sink_zero_outs] (the planner-gated pass that un-pins gradient live
   spans from [Train.grad_update]'s up-front zero-grads block): a [Zero_out] sinks to just before
   the first later statement accessing its node, stops at a [Workgroup_barrier], and stays in place
   when its node is never re-accessed in-routine.

   2. A forward chain of materialized unobservable intermediates: under [buffer_aliasing] the
   liveness-disjoint links share bytes (footprint shrinks), post-hoc host reads of the aliased
   intermediates raise the buffer-aliased [User_error] (the read guard), while the observable result
   stays readable. Golden parity: the result value is identical with the planner on and off.

   3. A training step (forward + backprop + SGD compiled as ONE routine, the whole-step program the
   planner targets): the loss trajectory is bitwise identical with the planner on and off (a
   miscolored interval corrupts values — this catches it), the loss stays host-readable (the
   observation intent [Train.grad_update] declares), and the step's working footprint shrinks.

   3b. A virtual parent forces [@|] to copy. With dedicated storage the slice is [Stored]. When a
   later writer reuses its bytes, the query reports [Unobservable_aliased] and the host read is
   refused (gh-ocannl-3007).

   4. An observable virtual result replays a non-observable buffer after the routine runs
   (gh-ocannl-2461). A separately stored virtual component extends that buffer's lifetime, while a
   materialized component shields it (gh-ocannl-2493).

   The [buffer_aliasing] gate is flipped via the environment between sections; the config is read
   afresh at each compile. Printed facts are booleans/PASS lines so the expected output stays
   backend-stable. Byte sizes and sharing pairs can differ between CPU statements and GPU segments.
   The slice and replay cases cut at each producer to keep the same disjoint lifetimes. *)

open Base
open Stdio
open Ocannl
module IDX = Train.IDX
open Nn_blocks.DSL_modules
module Tn = Ir.Tnode
module Asgns = Ir.Assignments
module Backends = Context.Backends
open Verdict.Claims

let () =
  let cap = 0x1_0000_0000 in
  let f = Backends.plan_arena_offsets ~cap in
  (match f [ (64, 8, "single", Some (0, 1)); (64, 8, "single", Some (2, 3)) ] with
  | Some ([ o1; o2 ], total) -> p "planner: disjoint same-prec share bytes" (o1 = o2 && total = 64)
  | _ -> p "planner: disjoint same-prec share bytes" false);
  (match f [ (64, 8, "single", Some (0, 2)); (64, 8, "single", Some (2, 3)) ] with
  | Some ([ o1; o2 ], total) ->
      p "planner: overlapping spans get disjoint bytes" (o1 <> o2 && total = 128)
  | _ -> p "planner: overlapping spans get disjoint bytes" false);
  (match f [ (64, 8, "single", Some (0, 1)); (64, 8, "int32", Some (2, 3)) ] with
  | Some ([ o1; o2 ], total) -> p "planner: cross-precision never shares" (o1 <> o2 && total = 128)
  | _ -> p "planner: cross-precision never shares" false);
  (match f [ (64, 8, "single", None); (64, 8, "single", Some (2, 3)) ] with
  | Some ([ o1; o2 ], total) -> p "planner: always-live conflicts with all" (o1 <> o2 && total = 128)
  | _ -> p "planner: always-live conflicts with all" false);
  (* Greedy by size: the large always-live pair claims low offsets; the two small disjoint items
     tuck into the same bytes. *)
  (match
     f
       [
         (16, 8, "single", Some (0, 1));
         (128, 8, "single", None);
         (16, 8, "single", Some (2, 3));
         (128, 8, "single", None);
       ]
   with
  | Some ([ s1; b1; s2; b2 ], total) ->
      p "planner: greedy-by-size packs small pair into one gap"
        (s1 = s2 && b1 <> b2 && total = 128 + 128 + 16)
  | _ -> p "planner: greedy-by-size packs small pair into one gap" false);
  match
    Backends.plan_arena_offsets ~cap:100 [ (64, 8, "single", None); (64, 8, "single", None) ]
  with
  | None -> p "planner: over-cap layout falls back" true
  | Some _ -> p "planner: over-cap layout falls back" false

(* Layer 1b: [Low_level.sink_zero_outs] on hand-built statement lists. Executed coverage of the sunk
   code is the train phase below: with the planner on, the whole-step routine runs with its
   zero-grads block sunk, and the loss trajectory must match the planner-off run bitwise. *)
let () =
  let module LL = Ir.Low_level in
  let tnode l = (NTDSL.init ~l ~prec:Ir.Ops.single ~o:[ 1 ] ~f:(fun _ -> 0.) ()).Tensor.value in
  let a = tnode "sink_a" and b = tnode "sink_b" and c = tnode "sink_c" in
  let idcs = [| Ir.Indexing.Fixed_idx 0 |] in
  let set t v = Ll_test.set t idcs v in
  let get t = Ll_test.get t idcs in
  let sunk lines = LL.flat_lines [ LL.sink_zero_outs (LL.unflat_lines lines) ] in
  (let result =
     sunk [ LL.Zero_out a; LL.Zero_out b; set c (LL.Constant 1.); set a (get c); set b (get a) ]
   in
   p "sink: zeros sink to their first access"
     (match result with
     | [
      LL.Set { tn = c1; _ };
      LL.Zero_out a1;
      LL.Set { tn = a2; _ };
      LL.Zero_out b1;
      LL.Set { tn = b2; _ };
     ] ->
         Tn.equal c1 c && Tn.equal a1 a && Tn.equal a2 a && Tn.equal b1 b && Tn.equal b2 b
     | _ -> false));
  (let result =
     sunk [ LL.Zero_out a; set c (LL.Constant 1.); LL.Workgroup_barrier; set a (get c) ]
   in
   p "sink: barrier blocks sinking"
     (match result with
     | [ LL.Set _; LL.Zero_out a1; LL.Workgroup_barrier; LL.Set _ ] -> Tn.equal a1 a
     | _ -> false));
  let same x y = Sexp.equal (LL.sexp_of_t x) (LL.sexp_of_t y) in
  let check label lines expected =
    let once = LL.sink_zero_outs (LL.unflat_lines lines) in
    p ("sink: " ^ label) (same once (LL.unflat_lines expected));
    p ("sink: idempotent for " ^ label) (same once (LL.sink_zero_outs once))
  in
  let za = LL.Zero_out a and zb = LL.Zero_out b and zc = LL.Zero_out c in
  let other = set c (LL.Constant 1.) in
  let use_a = set c (get a) and use_b = set c (get b) in
  let both = set c (Ll_test.add (get a) (get b)) in
  let all = set c (Ll_test.add (get c) (Ll_test.add (get a) (get b))) in
  let shared = [ za; zb; both ] in
  check "two zeros in source order at a shared reader" shared shared;
  let triple = [ za; zb; zc; all ] in
  check "three zeros in source order at a shared reader" triple triple;
  let use_ac = set a (Ll_test.add (get a) (get c)) in
  check "interleaved readers" [ za; zb; zc; use_ac; use_b ] [ za; zc; use_ac; zb; use_b ];
  check "repeated zero of one node" [ za; za; other; use_a ] [ other; za; za; use_a ];
  check "shared barrier"
    [ za; other; zb; LL.Workgroup_barrier ]
    [ other; za; zb; LL.Workgroup_barrier ];
  check "unread zero" [ za; other; use_b ] [ za; other; use_b ];
  let loop = Ll_test.loop_n (Ll_test.sym ()) 2 use_a in
  check "first read in a loop" [ za; other; loop ] [ other; za; loop ];
  (let i = Ll_test.sym () in
   let loop_barrier = Ll_test.loop_n i 2 LL.Workgroup_barrier in
   let result = sunk [ LL.Zero_out a; set c (LL.Constant 1.); loop_barrier; set a (get c) ] in
   p "sink: barrier nested in a For_loop blocks sinking"
     (match result with
     | [ LL.Set _; LL.Zero_out a1; LL.For_loop _; LL.Set _ ] -> Tn.equal a1 a
     | _ -> false));
  (let if_barrier = Ll_test.if_ (get c) LL.Workgroup_barrier in
   let result = sunk [ LL.Zero_out a; set c (LL.Constant 1.); if_barrier; set a (get c) ] in
   p "sink: barrier nested in an If blocks sinking"
     (match result with
     | [ LL.Set _; LL.Zero_out a1; LL.If _; LL.Set _ ] -> Tn.equal a1 a
     | _ -> false));
  (let j = Ll_test.sym () in
   let mma = Ll_test.tile_mma ~m:1 ~n:1 ~k:1 ~d:(b, idcs) ~a:(c, idcs) ~b:(c, idcs) LL.Noop in
   let result_top = sunk [ LL.Zero_out a; set c (LL.Constant 1.); mma; set a (get c) ] in
   p "sink: top-level Tile_mma blocks sinking"
     (match result_top with
     | [ LL.Set _; LL.Zero_out a1; LL.Tile_mma _; LL.Set _ ] -> Tn.equal a1 a
     | _ -> false);
   let loop_mma = Ll_test.loop_n j 2 mma in
   let result_loop = sunk [ LL.Zero_out a; set c (LL.Constant 1.); loop_mma; set a (get c) ] in
   p "sink: Tile_mma nested in a For_loop blocks sinking"
     (match result_loop with
     | [ LL.Set _; LL.Zero_out a1; LL.For_loop _; LL.Set _ ] -> Tn.equal a1 a
     | _ -> false));
  let result = sunk [ LL.Zero_out a; set c (LL.Constant 1.); set b (get c) ] in
  p "sink: never-reaccessed zero stays in place"
    (match result with LL.Zero_out a1 :: _ -> Tn.equal a1 a | _ -> false)

(* Even an idempotent sink would move this zero on its first application. *)
let () =
  let module LL = Ir.Low_level in
  let open Ll_test in
  let node = node_factory ~first_id:309900 ~dims:[| 1 |] () in
  let a = node "written_a" and b = node "written_b" and c = node "written_c" in
  let idx = [| Ir.Indexing.Fixed_idx 0 |] in
  let raw = LL.unflat_lines [ LL.Zero_out a; set c idx (LL.Constant 1.); set b idx (get a idx) ] in
  let name = "alias_as_written" in
  let lowered = optimize_scoped ~requests:(List.concat_map [ a; b; c ] ~f:stored) ~name ~raw raw in
  let ctx = Context.auto () in
  let received = ref None in
  let kernels_transform (o : LL.optimized) =
    received := Some o.llc;
    LL.Scheduled.whole o
  in
  Utils.with_stated_config
    [ ("buffer_aliasing", "true") ]
    (fun () ->
      ignore
        (Context.compile_lowered ~kernels_transform ctx (Context.lowering_as_written ~name lowered)
          : Context.code));
  Context.release ctx;
  p "sink: as-written transform receives the original zero before the unrelated set"
    (Option.exists !received ~f:(fun llc -> Sexp.equal (LL.sexp_of_t raw) (LL.sexp_of_t llc)))

(* Observe would exclude these intermediates from reuse, so both planners see the same unobserved
   nodes. Only a dedicated buffer reaches the authorization check. *)
let dedicated ctx tn =
  match (Tn.Placements.get (Context.placements ctx) tn, Context.observability ctx tn) with
  | Some (On_device, _), Not_observed -> true
  | _ -> false

(* A chain of materialized unobservable intermediates: h1 dies once h2 is computed, so h1/h3 (and
   h2/h4) can share bytes under the planner. The links are matmuls, not elementwise maps, on
   purpose: an elementwise chain gets merged into ONE parallel kernel by the GPU backends' aligned
   cross-nest fusion, where interleaving threads make sharing genuinely unsafe (segment-granularity
   liveness correctly refuses) — a reduction chain cannot merge, so it fissions into per-link
   kernels and both the statement-granularity (CPU) and segment-granularity (GPU) planners find the
   same disjoint spans, keeping this output backend-stable. *)
let chain_phase ~label () =
  Utils.settings.fixed_state_for_init <- Some 7;
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let mem0 = Context.get_used_memory ctx in
  let dim = 2048 in
  let x =
    TDSL.init ~l:"x" ~prec:Ir.Ops.single ~o:[ dim ]
      ~f:(fun idcs -> (Float.of_int (idcs.(0) % 7) *. 0.5) -. 1.)
      ()
  in
  let a_mat =
    TDSL.init ~l:"a_mat" ~prec:Ir.Ops.single ~i:[ dim ] ~o:[ dim ]
      ~f:(fun idcs ->
        if idcs.(0) = idcs.(1) then 0.5
        else Ll_test.weighted ~weights:[| 1; 1 |] ~modulus:3 ~offset:0. ~stride:0.001 idcs)
      ()
  in
  let%op h1 = relu (a_mat * x) in
  let%op h2 = relu (a_mat * h1) in
  let%op h3 = relu (a_mat * h2) in
  let%op h4 = relu (a_mat * h3) in
  let%op out = h4 ++ "i=>0" in
  let requests =
    [
      (h1.Tensor.value, Ir.Tnode.Materialize);
      (h2.Tensor.value, Ir.Tnode.Materialize);
      (h3.Tensor.value, Ir.Tnode.Materialize);
      (h4.Tensor.value, Ir.Tnode.Materialize);
    ]
  in
  let ctx = Train.forward_once ~requests ctx out in
  let mem_delta = Context.get_used_memory ctx - mem0 in
  let read name (t : Tensor.t) =
    match Context.get_values ctx t.Tensor.value with
    | (_ : float array) -> printf "%s: read %s: ok\n" label name
    | exception Utils.User_error msg
      when String.is_substring msg ~substring:(Tn.requests_phrase [ Observe ])
           && not (String.is_substring msg ~substring:"buffer-aliased") ->
        pf "%s: %s has dedicated unobserved storage" label name (dedicated ctx t.value)
    | exception Utils.User_error msg when String.is_substring msg ~substring:"buffer-aliased" ->
        printf "%s: read %s: raises buffer-aliased\n" label name;
        (* gh-ocannl-777: the query answers the same without attempting the read. *)
        pf "%s: %s is classified aliased up front" label name
          (match Context.observability ctx t.Tensor.value with
          | Unobservable_aliased [ v ] -> Tn.equal v t.Tensor.value
          | _ -> false)
  in
  read "h1" h1;
  read "h4" h4;
  read "out" out;
  let out_v = Context.get_values ctx out.Tensor.value in
  (out_v.(0), mem_delta)

(* A whole training step compiled as one routine: forward + zero-grads + backprop + SGD. Hidden
   activations (batch*d_hid floats, over the stack threshold) materialize because backprop revisits
   them; they and the SGD scratch are the aliasing candidates. Params and their grads (observation
   intent) keep dedicated buffers. *)
let train_phase () =
  Utils.settings.fixed_state_for_init <- Some 3;
  Tensor.unsafe_reinitialize ();
  (* Fan-scaled init: the default centered uniform diverges on a 4-layer 256-wide net. *)
  TDSL.default_param_init := NTDSL.xavier ~scale_sq:2.0 TDSL.O.uniform1;
  let ctx = Context.auto () in
  let mem0 = Context.get_used_memory ctx in
  let batch = 32 and d_in = 64 and d_hid = 256 in
  let xs =
    NTDSL.init ~l:"xs" ~prec:Ir.Ops.single ~b:[ batch ] ~o:[ d_in ]
      ~f:(fun idcs -> Float.sin (Float.of_int ((idcs.(0) * d_in) + idcs.(1))))
      ()
  in
  let ys =
    NTDSL.init ~l:"ys" ~prec:Ir.Ops.single ~b:[ batch ] ~o:[ 1 ]
      ~f:(fun idcs -> Float.cos (Float.of_int idcs.(0)))
      ()
  in
  (* Depth matters for the footprint assertion: in backprop the layer-k activation-gradient dies
     once the layer-(k-1) gradient is computed, so with 3+ hidden layers the gradient chain has
     liveness-disjoint links (whereas forward activations all stay live into the backward pass). *)
  let%op mlp x =
    { w4 }
    * relu
        ({ b3; o = [ d_hid ] }
        + { w3 }
          * relu ({ b2; o = [ d_hid ] } + ({ w2 } * relu ({ b1; o = [ d_hid ] } + ({ w1 } * x)))))
  in
  let%op err = mlp xs - ys in
  let%op scalar_loss = ((err *. err) ++ "...|... => |->0") /. !..batch in
  let update = Train.grad_update scalar_loss in
  let sgd = Train.sgd_update ~learning_rate:(TDSL.O.( !. ) 1e-6) scalar_loss in
  let ctx = Train.init_params ctx IDX.empty scalar_loss in
  let ctx, routine = Train.to_routine ctx IDX.empty (Asgns.sequence [ update; sgd ]) in
  let open Operation.At in
  let losses = ref [] in
  for _ = 1 to 6 do
    Train.run ctx routine;
    losses := (ctx, scalar_loss).@[0] :: !losses
  done;
  let losses = List.rev !losses in
  let mem_delta = Context.get_used_memory ctx - mem0 in
  (* Stderr only (not part of the compared stdout): concrete values for local debugging. *)
  eprintf "train losses: %s; step footprint: %d bytes\n%!"
    (String.concat ~sep:", " (List.map losses ~f:(Printf.sprintf "%.6f")))
    mem_delta;
  (losses, mem_delta)

let () =
  (* Section 1: planner off (the default). *)
  let out_off, chain_mem_off = chain_phase ~label:"gate-off" () in
  let losses_off, train_mem_off = train_phase () in
  (* Section 2: planner on. The config is re-read at each compile, so flipping the environment
     between sections works within one process. *)
  Unix.putenv "OCANNL_BUFFER_ALIASING" "true";
  let out_on, chain_mem_on = chain_phase ~label:"gate-on" () in
  let losses_on, train_mem_on = train_phase () in
  p "chain: result parity across buffer_aliasing" (Float.equal out_off out_on);
  p "chain: footprint reduced" (chain_mem_on < chain_mem_off);
  Verdict.pass_fail "train: loss trajectory parity across buffer_aliasing"
    (List.equal Float.equal losses_off losses_on);
  p "train: loss decreased" Float.(List.last_exn losses_off < List.hd_exn losses_off);
  (* Under the planner, [Low_level.sink_zero_outs] moves each gradient's Zero_out from the up-front
     zero-grads block to its first accumulation, so the backprop chain's live spans stagger: chain
     links two apart are liveness-disjoint and share bytes on both the statement-granularity (CPU)
     and segment-granularity (GPU) planners. *)
  p "train: footprint reduced" (train_mem_on < train_mem_off)

(* ahrefs/ocannl#2641: scoring a lowering under the planner asks which nodes may share bytes, a
   question about placements no compile has settled. The score used to settle them in the caller's
   lowering, so an analysis changed what was compiled after it. *)
let () =
  Utils.settings.fixed_state_for_init <- Some 3;
  Tensor.unsafe_reinitialize ();
  (* Over the default stack threshold, so the seal puts the constrained nodes on the device. *)
  let dim = 8192 in
  let node l = TDSL.init ~l ~prec:Ir.Ops.single ~o:[ dim ] ~f:(fun idcs -> Float.of_int idcs.(0)) in
  let x = node "score_x" () in
  let%op s1 = x + 1 in
  let%op s2 = s1 + 2 in
  let%op s3 = s2 + 3 in
  let%op s4 = s3 + 4 in
  (* Constrained, not placed: where each lives is the default's to say. *)
  let comp =
    Train.forward s4
    |> Ll_test.with_scratch_proposals
         ~never_virtual:[ s1.Tensor.value; s2.Tensor.value; s3.Tensor.value ]
  in
  let ctx = Context.auto () in
  let lowered = Context.lowered (Context.lower ~name:"score_footprint_chain" ctx comp IDX.empty) in
  let octx = lowered.Ir.Low_level.optimize_ctx in
  let nodes = Map.keys lowered.Ir.Low_level.traced_store in
  let state () =
    ( List.map nodes ~f:(fun tn -> Tn.Placements.get octx.Ir.Low_level.placements tn),
      Set.to_list octx.Ir.Low_level.alias_candidates )
  in
  let score () =
    Backends.score_footprint ~facts:(Context.backend_facts ctx)
      ~limits:(Context.hardware_limits ctx) ~static_indices:[] lowered
  in
  let same_state (modes, aliases) (modes', aliases') =
    List.equal
      (Option.equal (fun (m, by) (m', by') ->
           Tn.equal_memory_mode m m' && Tn.equal_provenance by by'))
      modes modes'
    && List.equal Tn.equal aliases aliases'
  in
  let before = state () in
  p_exists "score: (premise) the lowering has nodes whose placement is undecided" (fst before)
    ~f:(function
    | Some (Tn.Never_virtual, _) | None -> true
    | Some _ -> false);
  let first = score () in
  p "score: (premise) the planner lays the footprint out" (first.Ir.Low_level.fp_planned > 0);
  p "score: the caller's placements and alias candidates are as they were"
    (same_state before (state ()));
  p "score: asked again, it answers the same" (Ir.Low_level.equal_footprint first (score ()))

let cut_producers o =
  let module LL = Ir.Low_level in
  LL.Scheduled.cut o (LL.flat_lines [ o.LL.llc ])

let () =
  let width = 16 in
  let exact = Array.equal Float.equal in
  let expected bias = Array.init width ~f:(fun i -> Float.of_int (width + i) +. bias) in
  let run ~name ~aliasing ~observe =
    Unix.putenv "OCANNL_BUFFER_ALIASING" (Bool.to_string aliasing);
    Tensor.unsafe_reinitialize ();
    let batch, bindings = IDX.get_static_symbol ~static_range:2 IDX.empty in
    let slice_data =
      NTDSL.init ~l:"slice_data" ~prec:Ir.Ops.single ~b:[ 2 ] ~o:[ width ]
        ~f:(fun idx -> Float.of_int ((idx.(0) * width) + idx.(1)))
        ()
    in
    let%op slice_parent = slice_data + 1 in
    let%op copied = slice_parent @| batch in
    let%op slice_reader = copied + 10 in
    let%op slice_late = slice_reader + 20 in
    let%op slice_out = slice_late + 40 in
    let ctx, routine =
      Context.compile
        ~requests:
          ([
             (slice_parent.Tensor.value, Ir.Tnode.Require_virtual);
             (copied.Tensor.value, Ir.Tnode.Materialize);
             (slice_reader.Tensor.value, Ir.Tnode.Materialize);
             (slice_late.Tensor.value, Ir.Tnode.Materialize);
           ]
          @ if observe then [ (copied.Tensor.value, Observe) ] else [])
        ~name ~kernels_transform:cut_producers (Context.auto ()) (Train.forward slice_out) bindings
    in
    IDX.find_exn routine.Context.bindings batch := 1;
    let ctx = Context.run ctx routine in
    let slice = copied.Tensor.value in
    let location = Context.buffer_location ctx in
    pf "%s: copying slice %s the later writer's storage" name
      (if aliasing then "shares" else "is separate from")
      (Tn.is_slice slice
      && (not (Option.is_some (Context.slice_alias ctx slice)))
      &&
      match (location slice, location slice_late.Tensor.value) with
      | Some (pool, offset), Some (late_pool, late_offset) ->
          Bool.equal aliasing (pool = late_pool && offset = late_offset)
      | _ -> false);
    if aliasing then (
      p "slice: reused storage is classified aliased at the slice"
        (match Context.observability ctx slice with
        | Unobservable_aliased [ v ] -> Tn.equal v slice
        | _ -> false);
      p "slice: host read refuses the overwritten buffer"
        (match Context.get_values ctx slice with
        | _ -> false
        | exception Utils.User_error msg -> String.is_substring msg ~substring:"buffer-aliased"))
    else if observe then (
      p "slice: dedicated storage is classified stored"
        (match Context.observability ctx slice with Stored -> true | _ -> false);
      p "slice: host read returns the selected row"
        (exact (Context.get_values ctx slice) (expected 1.)))
    else
      p "slice: dedicated storage still requires observation"
        (dedicated ctx slice
        &&
        match Context.get_values ctx slice with
        | _ -> false
        | exception Utils.User_error msg ->
            String.is_substring msg ~substring:(Tn.requests_phrase [ Observe ]));
    Context.get_values ctx slice_out.Tensor.value
  in
  let observed = run ~name:"buffer_alias_slice_observed" ~aliasing:false ~observe:true in
  let reference = run ~name:"buffer_alias_slice_reference" ~aliasing:false ~observe:false in
  let result = run ~name:"buffer_alias_slice" ~aliasing:true ~observe:false in
  p "slice: forward result matches the dedicated run and the closed form"
    (exact result reference && exact reference observed && exact result (expected 71.))

let () =
  let open Ll_test in
  let width = 16 in
  let mk = node_factory ~first_id:246100 ~dims:[| width |] () in
  let run_replay ?launch_offset ~name ~aliasing ~stored () =
    Unix.putenv "OCANNL_BUFFER_ALIASING" (Bool.to_string aliasing);
    let early = mk "early" and tap = mk "tap" and middle = mk "middle" in
    let late = mk "late" and last = mk "last" and out = mk "out" in
    let bindings, launch =
      match launch_offset with
      | None -> (Idx.Empty, None)
      | Some offset ->
          let k, bindings = Idx.get_static_symbol Idx.Empty in
          (bindings, Some (k, offset))
    in
    let write tn value =
      let i = sym () in
      loop_n i width (set_at tn (iter i) (value i))
    in
    let plus source bias i = add (get source [| iter i |]) (c bias) in
    let tap_value i =
      let value = plus early 10. i in
      match launch with None -> value | Some (k, _) -> add value (embed k.Idx.static_symbol)
    in
    let llc =
      List.reduce_exn ~f:seq
        [
          write early tick;
          write tap tap_value;
          write middle (plus tap 20.);
          write late (plus middle 40.);
          write last (plus late 80.);
          write out (plus last 160.);
        ]
    in
    let materialized = [ early; middle; late; last ] @ if stored then [ tap ] else [] in
    let lowered =
      optimize
        ~requests:((tap, Tn.Observe) :: Ll_test.stored out)
        ~name ~materialized ~static_indices:(Idx.bound_symbols bindings) llc
    in
    let ctx, routine =
      Context.link
        (Context.compile_lowered ~kernels_transform:cut_producers (Context.auto ())
           (Context.lowering_as_written ~name ~bindings lowered))
    in
    Option.iter launch ~f:(fun (k, offset) -> Idx.find_exn routine.Context.bindings k := offset);
    (* The test config prefills fresh outputs, including those that share bytes. *)
    (Context.run ctx routine, early, tap, middle, last, out)
  in
  let ref_ctx, _, ref_tap, _, _, ref_out =
    run_replay ~name:"buffer_alias_replay_reference" ~aliasing:false ~stored:true ()
  in
  let ctx, early, tap, middle, last, out =
    run_replay ~name:"buffer_alias_replay" ~aliasing:true ~stored:false ()
  in
  let expected bias = Array.init width ~f:(fun i -> Float.of_int i +. bias) in
  let exact = Array.equal Float.equal in
  let ref_values = Context.get_values ref_ctx ref_tap in
  p "replay: the materialized reader matches the closed form" (exact ref_values (expected 11.));
  p "replay: the forward result matches its materialized run and the closed form"
    (let values = Context.get_values ctx out in
     exact values (expected 311.) && exact values (Context.get_values ref_ctx ref_out));
  let aliased ctx tn =
    match Context.observability ctx tn with
    | Unobservable_aliased [ v ] -> Tn.equal v tn
    | _ -> false
  in
  p "replay: unrelated intermediates still share storage" (aliased ctx middle && aliased ctx last);
  p "replay: the observable virtual result stays recomputable"
    (match Context.observability ctx tap with
    | Recomputable -> true
    | Unobservable_aliased [ root; leaf ] when Tn.equal root tap && Tn.equal leaf early ->
        eprintf "replay: Unobservable_aliased through the early buffer\n%!";
        false
    | status ->
        eprintf "replay: unexpected classification %s\n%!"
          (Option.value (Context.observability_tag status) ~default:"readable");
        false);
  p "replay: the host read matches the materialized reader"
    (match Context.get_values ctx tap with
    | values -> exact values ref_values
    | exception Utils.User_error msg ->
        eprintf "replay: %s\n%!" msg;
        false);
  let launch_ref, _, launch_tap, _, _, launch_ref_out =
    run_replay ~name:"buffer_alias_launch_reference" ~aliasing:false ~stored:false ~launch_offset:3
      ()
  in
  let launch_ctx, launch_early, _, _, _, launch_out =
    run_replay ~name:"buffer_alias_launch" ~aliasing:true ~stored:false ~launch_offset:3 ()
  in
  p "launch-bound replay: the virtual tap needs a launch index"
    (match Context.observability launch_ref launch_tap with
    | Launch_bound ([ root ], [ _ ]) -> Tn.equal root launch_tap
    | _ -> false);
  p "launch-bound replay: the early buffer can still alias" (aliased launch_ctx launch_early);
  p "launch-bound replay: the forward result matches the closed form with aliasing on and off"
    (exact (Context.get_values launch_ctx launch_out) (expected 314.)
    && exact (Context.get_values launch_ref launch_ref_out) (expected 314.))

(* The shared loop captures [tap] before its sibling [dep], so the stored tap retains a read of
   [dep]. The two stores of [dep] differ to distinguish a materialized tap's snapshot from a fresh
   read. A late gather makes [dep] a materialized shield while leaving its stored component in the
   lineage. *)
let () =
  let open Ll_test in
  (* A late-refused dependency must be larger than the stack threshold to own a buffer. *)
  let width = 8192 in
  let mk = node_factory ~first_id:246200 ~dims:[| width |] () in
  let run_case ~name ~aliasing ~shield ~stored =
    Unix.putenv "OCANNL_BUFFER_ALIASING" (Bool.to_string aliasing);
    let early = mk "early" and dep = mk "dep" and tap = mk "tap" in
    let forward = mk "forward" and late = mk "late" and out = mk "out" in
    let tap_at_read = mk "tap_at_read" in
    let at tn i = get tn [| iter i |] in
    let plus tn bias i = add (at tn i) (c bias) in
    let set tn value i = set_at tn (iter i) (value i) in
    let write tn value =
      let i = sym () in
      loop_n i width (set tn value i)
    in
    let forward_value i =
      let dep_value =
        if shield then gather ~tn:dep ~idcs:[| iter i |] ~dyn_axis:0 ~dyn_value:(embed i, iprec ())
        else at dep i
      in
      add (plus early 20. i) dep_value
    in
    let i = sym () in
    let llc =
      LL.unflat_lines
      @@ [
           write early tick;
           write dep (plus early 5.);
           loop_n i width (seq (set tap (plus dep 10.) i) (set dep (plus early 6.) i));
           write forward forward_value;
           write late (plus forward 100.);
           write out (plus late 40.);
         ]
      @ if stored then [ write tap_at_read (plus dep 10.) ] else []
    in
    let materialized =
      [ early; forward; late ] @ if stored then [ dep; tap; tap_at_read ] else []
    in
    let lowered =
      optimize
        ~requests:
          (((tap, Tn.Observe) :: Ll_test.stored out)
          @ if stored then [ (tap_at_read, Tn.Observe) ] else [])
        ~name ~materialized llc
    in
    let placements = lowered.LL.optimize_ctx.placements in
    let reads self source =
      p_exists
        (Stdlib.Format.asprintf "%s: stored replay reads %a" name Tn.Debug_name.pp
           (Tn.debug_name source))
        (Map.find_multi lowered.LL.optimize_ctx.computations self)
        ~f:(fun (_, code) -> Set.mem (LL.replay_facts ~placements ~self code).replay_reads source)
    in
    if not stored then (
      p (name ^ ": the tap is virtual") (known_virtual lowered tap);
      reads tap dep;
      if not shield then p (name ^ ": the dependency is virtual") (known_virtual lowered dep);
      reads dep early);
    let ctx, routine =
      Context.link
        (Context.compile_lowered ~kernels_transform:cut_producers (Context.auto ())
           (Context.lowering_as_written ~name lowered))
    in
    (Context.run ctx routine, early, dep, tap, out, tap_at_read)
  in
  let ref_ctx, _, _, ref_snapshot, ref_out, ref_tap =
    run_case ~name:"buffer_alias_components_reference" ~aliasing:false ~shield:false ~stored:true
  in
  let ref_tap = Context.get_values ref_ctx ref_tap
  and ref_out = Context.get_values ref_ctx ref_out in
  let exact = Array.equal Float.equal in
  let expected bias = Array.init width ~f:(fun i -> Float.of_int i +. bias) in
  p "components: the materialized snapshot keeps the earlier dependency value"
    (exact (Context.get_values ref_ctx ref_snapshot) (expected 16.));
  p "components: the materialized read-time tap and output match their closed forms"
    (exact ref_tap (expected 17.)
    && exact ref_out (Array.init width ~f:(fun i -> Float.of_int ((2 * i) + 168))));
  List.iter
    [
      ("buffer_alias_components", true, false);
      ("buffer_alias_components_no_alias", false, false);
      ("buffer_alias_shield", true, true);
      ("buffer_alias_shield_no_alias", false, true);
    ]
    ~f:(fun (name, aliasing, shield) ->
      let ctx, early, dep, tap, out, _ = run_case ~name ~aliasing ~shield ~stored:false in
      p
        (name ^ ": the upstream buffer has the expected aliasing")
        (match Context.observability ctx early with
        | Unobservable_aliased [ v ] -> shield && aliasing && Tn.equal v early
        | Not_observed -> (not (shield && aliasing)) && dedicated ctx early
        | _ -> false);
      if shield then p (name ^ ": the shield is stored") (dedicated ctx dep);
      p
        (name ^ ": the forward output matches the materialized run")
        (exact (Context.get_values ctx out) ref_out);
      p
        (name ^ ": the virtual tap is recomputable")
        (match Context.observability ctx tap with
        | Recomputable -> true
        | status ->
            eprintf "%s: %s\n%!" name
              (Option.value (Context.explain_observability ctx tap status) ~default:"readable");
            false);
      p
        (name ^ ": the host replay matches the materialized read-time tap")
        (match Context.get_values ctx tap with
        | values -> exact values ref_tap
        | exception Utils.User_error msg ->
            eprintf "%s: %s\n%!" name msg;
            false))

(* --- buffer_aliasing=true: Unobservable_aliased precedence over Not_observed, and comp-level
   Observe disabling aliasing and authorizing readback --- *)
let () =
  Utils.with_stated_config
    [ ("buffer_aliasing", "true") ]
    (fun () ->
      let width = 8192 in
      let make_chain ~name ~observe_early =
        let x =
          TDSL.ndarray
            (Array.init width ~f:(fun i -> Float.of_int (i + 1)))
            ~label:[ name ^ "_x" ]
            ~output_dims:[ width ] ()
        in
        let%op early = x + 1 in
        let%op mid = early + 2 in
        let%op late = mid + 3 in
        let%op out = late + 4 in
        let comp = Tensor.consume_forward_code out in
        let requests =
          [
            (early.value, Tn.Materialize);
            (mid.value, Tn.Materialize);
            (late.value, Tn.Materialize);
            (out.value, Tn.Materialize);
            (out.value, Tn.Observe);
          ]
          @ if observe_early then [ (early.value, Tn.Observe) ] else []
        in
        let ctx, routine =
          Context.compile ~name ~kernels_transform:cut_producers (Context.auto ()) comp IDX.empty
            ~requests
        in
        let ctx = Context.run ctx routine in
        (ctx, early, out)
      in
      let ctx_unobs, early_unobs, out_unobs =
        make_chain ~name:"ba_strict_unobs" ~observe_early:false
      in
      let ctx_obs, early_obs, out_obs = make_chain ~name:"ba_strict_obs" ~observe_early:true in
      p "aliasing: Materialize-only aliased early reports Unobservable_aliased, not Not_observed"
        (match Context.observability ctx_unobs early_unobs.value with
        | Context.Unobservable_aliased [ v ] -> Tn.equal v early_unobs.value
        | _ -> false);
      p "aliasing: Observe on early disables aliasing and authorizes strict Stored readback"
        ((match Context.observability ctx_obs early_obs.value with
           | Context.Stored -> true
           | _ -> false)
        && Array.equal Float.equal
             (Context.get_values ctx_obs early_obs.value)
             (Array.init width ~f:(fun i -> Float.of_int (i + 2))));
      p "aliasing: both arms produce exact output"
        (let want = Array.init width ~f:(fun i -> Float.of_int (i + 11)) in
         Array.equal Float.equal (Context.get_values ctx_unobs out_unobs.value) want
         && Array.equal Float.equal (Context.get_values ctx_obs out_obs.value) want))
