(* [Train.grad_update] requests [Observe] for gradients, leaving their placement open
   (docs/design/context-scoped-memory-modes.md, Never_virtual audit). This pins the per-lineage
   placement a parameter gradient gets in the archetypal flows:

   1. Fused fwd+bwd+sgd compiled as ONE routine: the gradient is written and consumed within the
   routine, so the lineage is free to virtualize it. (Under the retired global settlement,
   Never_virtual forced it [Local] -- the UNOBSERVABLE class -- despite gradients being the
   canonical thing users inspect; that was the "forcing a bad memory mode" spot.)

   2. Split flow compiled with raw [Context.compile] (no [Train.to_routine] output-guessing): the
   grad_update routine has no in-routine reader of the gradient, so this exposes what the resolver
   does for a cross-routine gradient without any materialization hint.

   3. Split flow via [Train.to_routine]: written-not-read nodes are guessed as outputs and get
   [Materialize] requests, so the gradient is [On_device] and readable across routines and from the
   host.

   4. Saliency (gh-ocannl-1743): a differentiable input that is NOT a parameter ([Require_grad]
   leaf) gets the same observation intent, so its gradient -- which no backprop code reads -- is
   read from the host after a raw [Context.compile] of [grad_update] alone, with no materialization
   hint. *)

open Base
open Stdio
open Ocannl
open Operation.DSL_modules
module IDX = Train.IDX
module Tn = Ir.Tnode
module Asgns = Ir.Assignments

let grad_of p = (Option.value_exn p.Tensor.diff).Tensor.grad

let param_by_label l name =
  Test_utils.Node_lookup.find_by_name_exn
    ~tnode:(fun t -> t.Tensor.value)
    (Set.to_list l.Tensor.params) name

let show_placement label ctx tn =
  (* [in context] is descriptive -- a virtualized gradient legitimately has no context entry, which
     is the point of legs 1 and 2. Observation intent is the claim this test exists to pin, on every
     lineage, so it is asserted here while the line keeps its shape. *)
  let observable = Tn.Placements.is_observed_lineage (Context.placements ctx) tn in
  printf "%s placement: %s; in context: %b; observable intent: %b\n" label
    (Tn.Placements.debug (Context.placements ctx) tn)
    (Context.mem ctx tn) observable;
  Verdict.claimf "%s carries observation intent" label observable

let show_values label ctx tn =
  printf "%s:" label;
  Array.iter (Context.get_values ctx tn) ~f:(fun v -> printf " %.2f" v);
  printf "\n"

let fused () =
  printf "=== 1. Fused fwd+bwd+sgd (one routine) ===\n";
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let%op l = { p = [ 2.; 3. ] } *. { xin = [ 4.; 5. ] } in
  let update = Train.grad_update l in
  let%op learning_rate = 0.1 in
  let sgd = Train.sgd_update ~learning_rate l in
  let ctx = Train.init_params ctx IDX.empty l in
  let ctx, routine = Train.to_routine ctx IDX.empty (Asgns.sequence [ update; sgd ]) in
  let ctx = Context.run ctx routine in
  let p = param_by_label l "p" in
  show_placement "fused grad" ctx (grad_of p);
  show_values "param after one fused step (expect p - 0.1*xin = 1.6 2.5)" ctx p.Tensor.value

let split_raw () =
  printf "=== 2. Split grad_update / sgd_update (raw Context.compile) ===\n";
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let%op l = { q = [ 2.; 3. ] } *. { yin = [ 4.; 5. ] } in
  let update = Train.grad_update l in
  let%op learning_rate = 0.1 in
  let sgd = Train.sgd_update ~learning_rate l in
  let q = param_by_label l "q" in
  try
    let ctx = Train.init_params ctx IDX.empty l in
    let ctx, gu_routine = Context.compile ctx update IDX.empty in
    let ctx = Context.run ctx gu_routine in
    show_placement "split(raw) grad after grad_update" ctx (grad_of q);
    let ctx, sgd_routine = Context.compile ctx sgd IDX.empty in
    let ctx = Context.run ctx sgd_routine in
    show_placement "split(raw) grad after sgd" ctx (grad_of q);
    show_values "param after one split step (expect q - 0.1*yin = 1.6 2.5)" ctx q.Tensor.value
  with e -> printf "split(raw) raised: %s\n" (Exn.to_string e)

let split_to_routine () =
  printf "=== 3. Split via Train.to_routine (output-guessing materializes) ===\n";
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let%op l = { r = [ 2.; 3. ] } *. { zin = [ 4.; 5. ] } in
  let update = Train.grad_update l in
  let%op learning_rate = 0.1 in
  let sgd = Train.sgd_update ~learning_rate l in
  let ctx = Train.init_params ctx IDX.empty l in
  let gu_ctx, gu_routine = Train.to_routine ctx IDX.empty update in
  let sgd_ctx, sgd_routine = Train.to_routine gu_ctx IDX.empty sgd in
  (* Run and probe through the routines' own contexts: those carry the allocations. *)
  let (_ : Context.t) = Context.run gu_ctx gu_routine in
  let ctx = Context.run sgd_ctx sgd_routine in
  let r = param_by_label l "r" in
  show_placement "split(to_routine) grad" ctx (grad_of r);
  show_values "grad values (= zin)" ctx (grad_of r);
  show_values "param after one split step (expect r - 0.1*zin = 1.6 2.5)" ctx r.Tensor.value

let saliency () =
  printf "=== 4. Saliency: a Require_grad input's gradient, host-read (raw Context.compile) ===\n";
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let sal = Tensor.term_init [| 4.; 5. |] ~label:[ "sal" ] ~grad_spec:Require_grad () in
  (* Per-cell distinct and nonlinear in [sal]: d/dsal (3 sal^2) = 6 sal. *)
  let%op l = !.3. *. sal *. sal in
  let update = Train.grad_update l in
  Verdict.p "sal is not a parameter" (not (Set.mem l.Tensor.params sal));
  (* No [try]: on a refusal the run fails, rather than a printed exception being promotable. *)
  let ctx, gu_routine = Context.compile ctx update IDX.empty in
  let ctx = Context.run ctx gu_routine in
  show_placement "saliency grad" ctx (grad_of sal);
  show_values "saliency grad (expect 6*sal = 24 30)" ctx (grad_of sal);
  Verdict.p_close "saliency grad equals 6*sal"
    (Context.get_values ctx (grad_of sal))
    [| 24.; 30. |]
    ~tol:(fun _ -> 1e-6)

let strict_grads_and_zero_first () =
  printf "=== 5. Strict observation on virtual grads, inert param backprop, and zero-first ===\n";
  Utils.with_stated_config
    [ ("strict_observation_requests", "true") ]
    (fun () ->
      (* 5a. Raw split grad_update: virtual gradient reads back cleanly under strict mode, and the
         parameter's inert Noop backprop neither drops Observe nor introduces extra Noop nodes. *)
      Tensor.unsafe_reinitialize ();
      let ctx = Context.auto () in
      let%op l = { sp = [ 2.; 3. ] } *. { sxin = [ 4.; 5. ] } in
      let update = Train.grad_update l in
      let sp = param_by_label l "sp" in
      let ctx = Train.init_params ctx IDX.empty l in
      let ctx, gu_routine = Context.compile ~name:"og_strict_split" ctx update IDX.empty in
      let ctx = Context.run ctx gu_routine in
      let g = grad_of sp in
      Verdict.p "strict raw split: virtual param grad is Recomputable"
        (match Context.observability ctx g with Context.Recomputable -> true | _ -> false);
      Verdict.p_close "strict raw split: virtual param grad reads back exact sxin"
        (Context.get_values ctx g) [| 4.; 5. |] ~tol:(fun _ -> 1e-6);
      (* 5b. Zero-first compile order: Train.zero_params_grads compiled BEFORE Train.grad_update
         ~accum_steps:2 succeeds without Already_sealed for BOTH vector and scalar
         ([output_dims:[1]]) parameters, authorizes strict readback of the accumulated gradients,
         and actually resets nonzero gradients on a second accumulation window. *)
      Tensor.unsafe_reinitialize ();
      let ctx = Context.auto () in
      let%op lz =
        ({ zp = [ 2.; 3. ] } *. { zxin = [ 4.; 5. ] })
        ++ "i => 0"
        + ({ zps = [ 2. ] } *. { zxs = [ 7. ] })
      in
      let zp = param_by_label lz "zp" in
      let zps = param_by_label lz "zps" in
      let gz = grad_of zp in
      let gzs = grad_of zps in
      let zero_comp = Train.zero_params_grads lz in
      let acc_comp = Train.grad_update ~accum_steps:2 lz in
      let ctx = Train.init_params ctx IDX.empty lz in
      let ctx, z_routine = Context.compile ~name:"og_zero_first" ctx zero_comp IDX.empty in
      let ctx, a_routine = Context.compile ~name:"og_accum_second" ctx acc_comp IDX.empty in
      let ctx = Context.run ctx z_routine in
      let ctx = Context.run ctx a_routine in
      Verdict.p_close "zero-first: gradient after 1 of 2 accum steps equals 0.5 * zxin"
        (Context.get_values ctx gz) [| 2.; 2.5 |] ~tol:(fun _ -> 1e-6);
      Verdict.p_close "zero-first: scalar gradient after 1 of 2 accum steps equals 0.5 * zxs"
        (Context.get_values ctx gzs) [| 3.5 |] ~tol:(fun _ -> 1e-6);
      let ctx = Context.run ctx a_routine in
      Verdict.p "zero-first: vector and scalar gradients are Stored under strict mode"
        ((match Context.observability ctx gz with Context.Stored -> true | _ -> false)
        && match Context.observability ctx gzs with Context.Stored -> true | _ -> false);
      Verdict.p_close "zero-first: accumulated gradient after 2 steps equals zxin"
        (Context.get_values ctx gz) [| 4.; 5. |] ~tol:(fun _ -> 1e-6);
      Verdict.p_close "zero-first: scalar accumulated gradient after 2 steps equals zxs"
        (Context.get_values ctx gzs) [| 7. |] ~tol:(fun _ -> 1e-6);
      (* Window 2 starting from nonzero gradients: z_routine must actually clear both buffers. *)
      let ctx = Context.run ctx z_routine in
      Verdict.p_close "zero-first window 2: reset clears nonzero vector gradient to 0"
        (Context.get_values ctx gz) [| 0.; 0. |] ~tol:(fun _ -> 1e-6);
      Verdict.p_close "zero-first window 2: reset clears nonzero scalar gradient to 0"
        (Context.get_values ctx gzs) [| 0. |] ~tol:(fun _ -> 1e-6);
      let ctx = Context.run ctx a_routine in
      Verdict.p_close "zero-first window 2: step 1 equals fresh 0.5 * zxin (not stale sum)"
        (Context.get_values ctx gz) [| 2.; 2.5 |] ~tol:(fun _ -> 1e-6);
      Verdict.p_close "zero-first window 2: scalar step 1 equals fresh 0.5 * zxs (not stale sum)"
        (Context.get_values ctx gzs) [| 3.5 |] ~tol:(fun _ -> 1e-6);
      (* Explicit Require_virtual on a scalar gradient still overrides standalone observed
         zeroing. *)
      Tensor.unsafe_reinitialize ();
      let%op lrv = { rvps = [ 2. ] } *. { rvxs = [ 7. ] } in
      let rvps = param_by_label lrv "rvps" in
      let grv = grad_of rvps in
      let rv_zero =
        Asgns.with_requests [ (grv, Tn.Require_virtual) ] (Train.zero_params_grads lrv)
      in
      let rv_ctx = Train.init_params (Context.auto ()) IDX.empty lrv in
      let rv_ctx, _ = Context.compile ~name:"og_zero_rv_scalar" rv_ctx rv_zero IDX.empty in
      Verdict.p "zero-first: explicit Require_virtual keeps standalone scalar gradient Virtual"
        (Tn.Placements.known_virtual (Context.placements rv_ctx) grv);
      (* 5c. Compiling diff.backprop alone (without zero_grads) still carries the inert parameter
         gradient's Observe request merged by Tensor.assemble_backprop. *)
      Tensor.unsafe_reinitialize ();
      let%op lb = { bp = [ 2.; 3. ] } *. { bxin = [ 4.; 5. ] } in
      let bp = param_by_label lb "bp" in
      let gbp = grad_of bp in
      let ldiff = Option.value_exn lb.Tensor.diff in
      let bprop_only = Asgns.sequence [ [%cd lb.grad =: 1.]; ldiff.Tensor.backprop ] in
      let ctx0 = Train.init_params (Context.auto ()) IDX.empty lb in
      let z_no_obs =
        Asgns.with_requests
          [ (gbp, Tn.Materialize) ]
          (Asgns.For_tests.without_requests (Tn.equal gbp) (Train.zero_params_grads lb))
      in
      let ctx0, zr = Context.compile ~name:"og_bprop_zero" ctx0 z_no_obs IDX.empty in
      let ctx0 = Context.run ctx0 zr in
      let ctx, br = Context.compile ~name:"og_bprop_only" ctx0 bprop_only IDX.empty in
      let ctx = Context.run ctx br in
      Verdict.p "strict backprop-only: inert parameter grad carries Observe from assemble_backprop"
        (Tn.Placements.is_observed_lineage (Context.placements ctx) gbp
        && match Context.observability ctx gbp with Context.Stored -> true | _ -> false);
      Verdict.p_close "strict backprop-only: parameter grad equals bxin"
        (Context.get_values ctx gbp) [| 4.; 5. |] ~tol:(fun _ -> 1e-6))

let () =
  fused ();
  split_raw ();
  split_to_routine ();
  saliency ();
  strict_grads_and_zero_first ()
