(* gh-ocannl-2989 (SHP-7): pin the single-parse and arity-check boundary for einsum specs.
   Construction of [Shape.einsum_spec] and [Shape.make_update_step] is lazy and neither raises nor
   taints; [Shape.propagate_shapes] forces the parse and arity check before any session write; an
   unregistered step passed to [Shape.get_projections] and [Shape.product_space_shape] preserve
   their refusal diagnostics. *)

open Base
open Ocannl
open Nn_blocks.DSL_modules
open Verdict.Claims

let leaf () = NTDSL.term ~fetch_op:(Constant 2.) ()

let () =
  Verdict.case "binary einsum with 3-operand spec" (fun () ->
      Tensor.unsafe_reinitialize ();
      let x = leaf () and y = leaf () in
      let msg =
        match NTDSL.einsum "a; b; c => a" x y () with
        | _ -> None
        | exception Row.Shape_error (msg, _) -> Some msg
      in
      p "refused with exact binary arity diagnostic"
        (Option.equal String.equal msg
           (Some "Invalid einsum spec (expected two arguments): a; b; c => a"));
      p "leaves session untainted" (Option.is_none (Shape.taint_provenance ()));
      let usable =
        match NTDSL.einsum "a; a => a" (leaf ()) (leaf ()) () with
        | _ -> true
        | exception Row.Shape_error _ -> false
      in
      p "permits a subsequent valid binary einsum" usable);
  Verdict.case "lazy parse on malformed spec" (fun () ->
      Tensor.unsafe_reinitialize ();
      let s1 = Shape.make ~output_dims:[ 2 ] ~debug_name:"s1" ~id:10 () in
      let s2 = Shape.make ~output_dims:[ 2 ] ~debug_name:"s2" ~id:11 () in
      let res = Shape.make ~output_dims:[ 2 ] ~debug_name:"res" ~id:12 () in
      let bad_spec = Shape.einsum_spec "a; b => => a" in
      let bad_with_source = Shape.einsum_spec ~source:"src_spec" "a; b => => a" in
      p "einsum_spec construction does not raise on malformed syntax" true;
      p "equal_einsum_spec does not force lazy parse"
        (Shape.equal_einsum_spec bad_spec (Shape.einsum_spec "a; b => => a"));
      p "sexp_of_einsum_spec does not force lazy parse"
        (not (String.is_empty (Sexp.to_string (Shape.sexp_of_einsum_spec bad_spec))));
      let step =
        Shape.make_update_step ~shape:res
          ~logic:(Broadcast (Einsum (bad_spec, []), s1, s2))
          ~neutral_elem:None ~result_prec:None
      in
      p "sexp_of_update_step does not force lazy parse"
        (not (String.is_empty (Sexp.to_string (Shape.sexp_of_update_step step))));
      p "make_update_step leaves session untainted" (Option.is_none (Shape.taint_provenance ()));
      let parse_err =
        match Shape.propagate_shapes step with
        | () -> None
        | exception Utils.User_error msg -> Some msg
      in
      p "propagate_shapes refuses malformed syntax with User_error"
        (Option.exists parse_err ~f:(fun msg ->
             String.is_prefix msg ~prefix:"Shape.einsum_of_spec: while parsing: a; b => => a error:"));
      p "malformed syntax refusal leaves session untainted"
        (Option.is_none (Shape.taint_provenance ()));
      let step_with_source =
        Shape.make_update_step ~shape:res
          ~logic:(Broadcast (Einsum (bad_with_source, []), s1, s2))
          ~neutral_elem:None ~result_prec:None
      in
      let source_err =
        match Shape.propagate_shapes step_with_source with
        | () -> None
        | exception Utils.User_error msg -> Some msg
      in
      p "malformed spec with source quotes source and evaluated exec"
        (Option.exists source_err ~f:(fun msg ->
             String.is_prefix msg
               ~prefix:
                 "Shape.einsum_of_spec: while parsing: src_spec (evaluated as: a; b => => a) error:")));
  Verdict.case "unregistered step through get_projections" (fun () ->
      Tensor.unsafe_reinitialize ();
      let s1 = Shape.make ~output_dims:[ 2 ] ~debug_name:"s1" ~id:20 () in
      let s2 = Shape.make ~output_dims:[ 2 ] ~debug_name:"s2" ~id:21 () in
      let res = Shape.make ~output_dims:[ 2 ] ~debug_name:"res" ~id:22 () in
      let step =
        Shape.make_update_step ~shape:res
          ~logic:(Broadcast (Einsum (Shape.einsum_spec "a; b; c => a", []), s1, s2))
          ~neutral_elem:None ~result_prec:None
      in
      let msg =
        match Shape.get_projections step with
        | _ -> None
        | exception Row.Shape_error (msg, _) -> Some msg
      in
      p "unregistered wrong-arity step is still refused with exact arity diagnostic"
        (Option.equal String.equal msg
           (Some "Invalid einsum spec (expected two arguments): a; b; c => a")));
  Verdict.case "product_space_shape boundaries" (fun () ->
      Tensor.unsafe_reinitialize ();
      let s1 = Shape.make ~output_dims:[ 2 ] ~debug_name:"s1" ~id:30 () in
      let s2 = Shape.make ~output_dims:[ 2 ] ~debug_name:"s2" ~id:31 () in
      let res = Shape.make ~output_dims:[ 2 ] ~debug_name:"res" ~id:32 () in
      let arity_msg =
        match
          Shape.product_space_shape ~shape:res
            ~logic:(Broadcast (Einsum (Shape.einsum_spec "a; b; c => a", []), s1, s2))
        with
        | _ -> None
        | exception Row.Shape_error (msg, _) -> Some msg
      in
      p "product_space_shape refuses wrong-arity binary spec with exact diagnostic"
        (Option.equal String.equal arity_msg
           (Some "product_space_shape: invalid binary einsum spec: a; b; c => a"));
      let block_msg =
        match
          Shape.product_space_shape ~shape:res
            ~logic:
              (Block { spec = Shape.einsum_spec "a => => b"; delayed_vars = []; rhses = [ s1; s2 ] })
        with
        | _ -> None
        | exception Row.Shape_error (msg, _) -> Some msg
      in
      p "product_space_shape refuses Block before forcing malformed spec parse"
        (Option.exists block_msg ~f:(fun msg ->
             String.is_substring msg ~substring:"require an einsum-family operation")));
  Verdict.case "shared einsum_spec across arities" (fun () ->
      Tensor.unsafe_reinitialize ();
      let s1 = Shape.make ~output_dims:[ 2 ] ~debug_name:"s1" ~id:40 () in
      let s2 = Shape.make ~output_dims:[ 2 ] ~debug_name:"s2" ~id:41 () in
      let res1 = Shape.make ~output_dims:[ 2 ] ~debug_name:"res1" ~id:42 () in
      let res2 = Shape.make ~output_dims:[ 2 ] ~debug_name:"res2" ~id:43 () in
      let shared = Shape.einsum_spec "a; a => a" in
      let bin_step =
        Shape.make_update_step ~shape:res1
          ~logic:(Broadcast (Einsum (shared, []), s1, s2))
          ~neutral_elem:None ~result_prec:None
      in
      Shape.propagate_shapes bin_step;
      let unary_step =
        Shape.make_update_step ~shape:res2
          ~logic:(Transpose (Permute (shared, []), s1))
          ~neutral_elem:None ~result_prec:None
      in
      let mismatch_msg =
        match Shape.propagate_shapes unary_step with
        | () -> None
        | exception Row.Shape_error (msg, _) -> Some msg
      in
      p "reusing a binary-cached einsum_spec in Permute still refuses with exact arity diagnostic"
        (Option.equal String.equal mismatch_msg
           (Some "Invalid permutation spec (expected one argument): a; a => a"));
      p "reused-spec arity mismatch leaves session untainted"
        (Option.is_none (Shape.taint_provenance ())))
