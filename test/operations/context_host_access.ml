(* Regression test for gh-ocannl-333: tensor data lives only on devices, and all CPU-side value
   access is an on-demand, context-mediated device-to-host transfer.

   The key invariants pinned here: - A large (>16-element) ndarray-backed literal carries no host
   copy on its tensor node; its data is uploaded into each context that links it. Compiling/running
   the SAME literal-bearing graph into two INDEPENDENT contexts initializes both identically (the
   [Host_inits] table is read, not consumed) — this is the assertion that would fail if init data
   were a one-shot global cache. - [Context.set_values] / [Context.get_values] round-trip values
   through the device buffer. - The context-aware [At] accessors read/write individual elements. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules

let big = Array.init 20 ~f:Float.of_int

let () =
  (* --- Multi-context initialization of one ndarray-backed literal --- [t] is created once; each
     call builds a fresh graph reading it and runs it in an independent context, so the same literal
     is uploaded into both. *)
  let t = TDSL.ndarray big ~label:[ "lit" ] ~output_dims:[ 20 ] () in
  let read_in_fresh_context () =
    let%op out = t + t in
    let ctx = Context.cpu () in
    let ctx = Train.forward_once ctx out in
    Context.get_values ctx t.Tensor.value
  in
  let v1 = read_in_fresh_context () in
  let v2 = read_in_fresh_context () in
  Verdict.p "literal matches source in ctx1" (Array.equal Float.equal v1 big);
  Verdict.p "literal matches across two independent contexts" (Array.equal Float.equal v1 v2);

  (* --- set_values / get_values round-trip through the device buffer --- *)
  let%op out = t + t in
  let ctx = Context.cpu () in
  let ctx = Train.forward_once ctx out in
  let doubled = Array.map big ~f:(fun x -> 2. *. x) in
  Verdict.p "out = t + t computed on device"
    (Array.equal Float.equal (Context.get_values ctx out.Tensor.value) doubled);
  let fresh = Array.init 20 ~f:(fun i -> Float.of_int (100 + i)) in
  let ctx = Context.set_values ctx out.Tensor.value fresh in
  Verdict.p "set_values/get_values round-trip"
    (Array.equal Float.equal (Context.get_values ctx out.Tensor.value) fresh);

  (* --- context-aware At accessors --- *)
  Stdio.printf "At get element 3: %.1f\n" Operation.At.((ctx, out).@[3]);
  let ctx = Operation.At.((ctx, out).@{[| 0 |]} <- 42.0) in
  Stdio.printf "At set then get element 0: %.1f\n" Operation.At.((ctx, out).@[0]);

  (* --- the single-index setter writes the value, not the gradient (gh-ocannl-2650) --- [out] has
     no gradient, so writing through the gradient would not reach the value it reads back. *)
  let ctx = Operation.At.((ctx, out).@[1] <- 7.0) in
  Verdict.p "At .@[]<- writes the value of a gradient-free tensor"
    (Float.equal Operation.At.((ctx, out).@[1]) 7.0);
  ignore (ctx : Context.t);

  (* A parameter, so it has a gradient and accepts host writes: after one backprop step, [x]'s value
     is [1; 2; 3; 4] and its gradient under [loss = sum (x *. x)] is [2; 4; 6; 8]. Each setter must
     write its own node and leave the other one as the step left it. *)
  let x = TDSL.param ~values:[| 1.; 2.; 3.; 4. |] "x" ~output_dims:[ 4 ] () in
  let%op loss = (x *. x) ++ "...|...->... => 0" in
  let grad = (Option.value_exn ~here:[%here] x.Tensor.diff).grad in
  let update =
    Train.grad_update loss |> Ir.Assignments.with_requests [ (grad, Ir.Tnode.Materialize) ]
  in
  let ctx = Context.cpu () in
  let ctx = Train.init_params ctx Train.IDX.empty loss in
  let ctx, routine = Context.compile ctx update Train.IDX.empty in
  let ctx = Context.run ctx routine in
  Verdict.p "the backprop step computed d(sum x^2)/dx[2] = 6"
    (Float.equal Operation.At.((ctx, x).@%[2]) 6.0);
  let ctx = Operation.At.((ctx, x).@[2] <- 100.0) in
  Verdict.p "At .@[]<- writes the value" (Float.equal Operation.At.((ctx, x).@[2]) 100.0);
  Verdict.p "At .@[]<- leaves the gradient untouched"
    (Float.equal Operation.At.((ctx, x).@%[2]) 6.0);
  let ctx = Operation.At.((ctx, x).@%[0] <- -1.0) in
  Verdict.p "At .@%[]<- writes the gradient" (Float.equal Operation.At.((ctx, x).@%[0]) (-1.0));
  Verdict.p "At .@%[]<- leaves the value untouched" (Float.equal Operation.At.((ctx, x).@[0]) 1.0);
  ignore (ctx : Context.t)
