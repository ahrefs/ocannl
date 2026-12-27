(* ahrefs/ocannl#3081: [Bench_harness.compile_shipped_kernel] must recompile a shipped kernel in the
   exact statement order that shipped, even under [buffer_aliasing=true].

   [Backends.compile_lowered] runs [maybe_sink_zeros] before invoking [~lowered_transform].
   [Low_level.sink_zero_outs] is not idempotent: given two [Zero_out] statements that share their
   next reader, each application moves the earlier one beside the reader and leaves the later one in
   place, swapping their order. Because a shipped segment has already passed through
   [maybe_sink_zeros] once, passing an identity [~lowered_transform] to
   [Context.compile_lowered_outcome] sank the segment's zeros a second time and compiled a different
   statement order than the kernel that shipped. *)

open Base
open Stdio
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module LL = Ir.Low_level
module Tn = Ir.Tnode
module H = Bench_harness

let () = Utils.settings.output_debug_files_in_build_directory <- true

let zeros_of llc =
  List.filter_map (LL.flat_lines [ llc ]) ~f:(function LL.Zero_out tn -> Some tn | _ -> None)

let normalize_routine_name ~from ~to_ src = String.substr_replace_all src ~pattern:from ~with_:to_

let run_case ~ctx ~prefix ~expect_swapped =
  let x_vals = [| 10.; 20.; 30.; 40. |] in
  let x =
    NTDSL.ndarray x_vals
      ~label:[ prefix ^ "_x" ]
      ~batch_dims:[] ~input_dims:[] ~output_dims:[ 4 ] ()
  in
  let a =
    Tensor.term ~grad_spec:Tensor.Require_grad ~label:[ prefix ^ "_a" ] ~output_dims:[ 4 ] ()
  in
  let b =
    Tensor.term ~grad_spec:Tensor.Require_grad ~label:[ prefix ^ "_b" ] ~output_dims:[ 4 ] ()
  in
  let z_a = (Option.value_exn a.Tensor.diff).Tensor.grad in
  let z_b = (Option.value_exn b.Tensor.diff).Tensor.grad in
  let out = NTDSL.term ~label:[ prefix ^ "_out" ] ~output_dims:[ 4 ] () in
  let zero tn shape =
    Ir.Assignments.comp
      ~embedded:(Set.singleton (module Tn) tn)
      (Ir.Assignments.Leaf
         (Fetch { array = tn; fetch_op = Constant 0.; dims = lazy (Shape.to_dims shape) }))
  in
  let comp =
    Ir.Assignments.sequence
      [
        zero z_a a.Tensor.shape;
        zero z_b b.Tensor.shape;
        [%cd
          out =: a.grad + b.grad;
          out =+ x];
      ]
  in
  let ctx, shipped =
    Context.compile
      ~requests:
        [
          (z_a, Materialize);
          (z_b, Materialize);
          (out.Tensor.value, Materialize);
          (out.Tensor.value, Observe);
        ]
      ~name:prefix ctx comp Ir.Indexing.Empty
  in
  let shipped_src = Test_utils.Generated.read prefix in
  Train.run ctx shipped;
  Context.sync ctx;
  let segs = H.open_segments shipped in
  let shipped_seg = List.hd_exn segs in
  let shipped_zeros = zeros_of shipped_seg.LL.llc in
  let expected_shipped_zeros = if expect_swapped then [ z_b; z_a ] else [ z_a; z_b ] in
  let recompiled_name = Printf.sprintf "%s__kernel0" prefix in
  let bind, compile =
    H.compile_shipped_kernel ~ctx ~bindings:Ir.Indexing.Empty ~i:0 shipped shipped_seg
  in
  let ctx, recompiled =
    match compile () with
    | Ok pair -> pair
    | Error failure -> Ir.Schedule_outcome.raise_failure failure
  in
  let recompiled_src = Test_utils.Generated.read recompiled_name in
  let recompiled_segs = H.open_segments recompiled in
  let recompiled_seg = List.hd_exn recompiled_segs in
  let recompiled_zeros = zeros_of recompiled_seg.LL.llc in
  let facts = Context.backend_facts ctx in
  let norm src = Test_utils.Generated.normalize_minted ~facts src in
  let normalized_shipped_src = norm shipped_src in
  let normalized_recompiled_src =
    norm (normalize_routine_name ~from:recompiled_name ~to_:prefix recompiled_src)
  in
  if not (String.equal normalized_shipped_src normalized_recompiled_src) then
    eprintf
      "%s: generated source diverged (not part of the golden):\n\
       --- shipped ---\n\
       %s\n\
       --- recompiled ---\n\
       %s\n\
       %!"
      prefix shipped_src recompiled_src;
  let ctx = Context.set_values ctx z_a [| 100.; 100.; 100.; 100. |] in
  let ctx = Context.set_values ctx z_b [| 200.; 200.; 200.; 200. |] in
  let ctx = Context.set_values ctx out.Tensor.value [| -99.; -99.; -99.; -99. |] in
  bind recompiled;
  Train.run ctx recompiled;
  Context.sync ctx;
  let got = Context.get_values ctx out.Tensor.value in
  ( ctx,
    List.length segs = 1,
    List.equal Tn.equal shipped_zeros expected_shipped_zeros,
    List.length recompiled_segs = 1,
    List.equal Tn.equal recompiled_zeros shipped_zeros,
    Sexp.equal (LL.sexp_of_t recompiled_seg.LL.llc) (LL.sexp_of_t shipped_seg.LL.llc),
    String.equal normalized_shipped_src normalized_recompiled_src,
    Ll_test.close got x_vals )

let () =
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  eprintf "shipped_kernel_order: on the %s backend (not part of the golden)\n%!" backend;
  Test_utils.Generated.init ~backend_name:backend;
  (* Leg 1: explicitly disable buffer_aliasing so an inherited OCANNL_BUFFER_ALIASING=true cannot
     sink zeros on this leg -- zero order stays [z_a; z_b] and recompilation emits the same IR and
     generated source. *)
  Unix.putenv "OCANNL_BUFFER_ALIASING" "false";
  let ( ctx,
        off_one_seg,
        off_shipped_order,
        off_recomp_one_seg,
        off_zeros_match,
        off_llc_match,
        off_src_match,
        off_exec_ok ) =
    run_case ~ctx ~prefix:"sko_off" ~expect_swapped:false
  in
  p "aliasing off: shipped routine is one segment with source zero order [z_a; z_b]"
    (off_one_seg && off_shipped_order);
  p "aliasing off: compile_shipped_kernel preserves lowered IR and zero order"
    (off_recomp_one_seg && off_zeros_match && off_llc_match);
  p "aliasing off: compile_shipped_kernel emits identical generated source" off_src_match;
  p "aliasing off: recompiled kernel executes with the discriminating output" off_exec_ok;
  (* Leg 2: buffer_aliasing on -- initial compile sinks the two shared-reader zeros to [z_b; z_a],
     and compile_shipped_kernel must keep that shipped order instead of sinking a second time. *)
  Unix.putenv "OCANNL_BUFFER_ALIASING" "true";
  let ( ctx,
        on_one_seg,
        on_shipped_order,
        on_recomp_one_seg,
        on_zeros_match,
        on_llc_match,
        on_src_match,
        on_exec_ok ) =
    run_case ~ctx ~prefix:"sko_on" ~expect_swapped:true
  in
  Context.release ctx;
  p "aliasing on: initial compile sinks shared-reader zeros to [z_b; z_a] in one shipped segment"
    (on_one_seg && on_shipped_order);
  p "aliasing on: compile_shipped_kernel keeps shipped lowered IR and zero order [z_b; z_a]"
    (on_recomp_one_seg && on_zeros_match && on_llc_match);
  p "aliasing on: compile_shipped_kernel emits identical generated source" on_src_match;
  p "aliasing on: recompiled kernel executes with the discriminating output" on_exec_ok
