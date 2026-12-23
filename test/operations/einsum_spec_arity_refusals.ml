(* gh-ocannl-2989 (SHP-7): pin the single-parse and arity-check boundary for einsum specs.
   Construction of [Shape.einsum_spec] and [Shape.make_update_step] is lazy and neither raises nor
   taints; [Shape.propagate_shapes] forces the parse and arity check before any session write;
   [Shape.product_space_shape] preserves its refusal diagnostics. [Shape.get_projections] refuses a
   step [Shape.propagate_shapes] never registered, whatever its spec, and changes nothing
   (gh-ocannl-3010). *)

open Base
open Ocannl
open Nn_blocks.DSL_modules
open Verdict.Claims

let leaf () = NTDSL.term ~fetch_op:(Constant 2.) ()
let shape_error f = match f () with () -> None | exception Row.Shape_error (msg, _) -> Some msg

(* Any other exception is a text no claim expects, so the claims after the read still report. *)
let projections_refusal step =
  try shape_error (fun () -> ignore (Shape.get_projections step : Ir.Indexing.projections))
  with exn -> Some (Exn.to_string exn)

let unregistered shape =
  "get_projections: the update step of " ^ shape
  ^ " is not registered in the current inference session; call Shape.propagate_shapes on it first"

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
      let vec name id = Shape.make ~output_dims:[ 2 ] ~debug_name:name ~id () in
      let s1 = vec "s1" 20 and s2 = vec "s2" 21 in
      let einsum_step spec res =
        Shape.make_update_step ~shape:res
          ~logic:(Broadcast (Einsum (Shape.einsum_spec spec, []), s1, s2))
          ~neutral_elem:None ~result_prec:None
      in
      (* Unrelated open work: a closure would commit it, guessing its rows. *)
      let unrelated = Shape.make ~debug_name:"unrelated" ~id:24 () in
      Shape.propagate_shapes
        (Shape.make_update_step ~shape:unrelated
           ~logic:(Transpose (Pointwise_un, s1))
           ~neutral_elem:None ~result_prec:None);
      let well_formed = einsum_step "a; a => a" (vec "res" 22) in
      let wrong_arity = einsum_step "a; b; c => a" (vec "bad_res" 23) in
      let before = Tensor.checkpoint ~label:"before the refusals" () in
      p "an unregistered step is refused, naming its result and the missing call"
        (Option.equal String.equal (projections_refusal well_formed)
           (Some (unregistered "#22 res")));
      p "an unregistered wrong-arity step is refused the same way"
        (Option.equal String.equal (projections_refusal wrong_arity)
           (Some (unregistered "#23 bad_res")));
      p "the refusals leave the unrelated shape open" (not unrelated.closed);
      p_empty "the refusals change nothing in the session"
        ~over:Tensor.For_testing.restore_categories
        (Tensor.For_testing.checkpoint_differences before);
      p "propagating the wrong-arity step reports the arity diagnostic"
        (Option.equal String.equal
           (shape_error (fun () -> Shape.propagate_shapes wrong_arity))
           (Some "Invalid einsum spec (expected two arguments): a; b; c => a"));
      Shape.propagate_shapes well_formed;
      p "the refused step yields its projections once propagated"
        (Array.equal Int.equal (Shape.get_projections well_formed).lhs_dims [| 2 |]));
  Verdict.case "unregistered step beside open work that cannot close yet" (fun () ->
      Tensor.unsafe_reinitialize ();
      let x = NTDSL.term ~fetch_op:(Constant 2.) ~output_dims:[ 8 ] () in
      (* A padded window whose kernel nothing has sized yet: a closure here fails, and taints. *)
      let k = Shape.get_variable_ref "k" in
      let windowed = NTDSL.einsum1 ~capture_dims:[ k ] "2*o=+k => o" x () in
      let step =
        Shape.make_update_step
          ~shape:(Shape.make ~debug_name:"res" ~id:1_000_022 ())
          ~logic:(Transpose (Pointwise_un, x.shape))
          ~neutral_elem:None ~result_prec:None
      in
      p "the step is refused as unregistered"
        (Option.equal String.equal (projections_refusal step) (Some (unregistered "#1000022 res")));
      p "the refusal leaves the session untainted" (Option.is_none (Shape.taint_provenance ()));
      Shape.set_dim k 3;
      p "the open work closes once its kernel is sized"
        (Option.is_none (shape_error (fun () -> ignore (Shape.to_dims windowed.shape : int array)))));
  Verdict.case "unregistered step in a tainted session" (fun () ->
      Tensor.unsafe_reinitialize ();
      let vec name id d = Shape.make ~output_dims:[ d ] ~debug_name:name ~id () in
      let s2 = vec "s2" 20 2 and s3 = vec "s3" 21 3 in
      let step id =
        Shape.make_update_step ~shape:(vec "res" id 2)
          ~logic:(Broadcast (Einsum (Shape.einsum_spec "a; a => a", []), s2, s3))
          ~neutral_elem:None ~result_prec:None
      in
      let failure = shape_error (fun () -> Shape.propagate_shapes (step 22)) in
      p "a conflicting propagation taints the session"
        (Option.is_some failure && Option.is_some (Shape.taint_provenance ()));
      p "an unregistered step is then refused with the taint, not as unregistered"
        (Option.exists
           (projections_refusal (step 23))
           ~f:(fun msg ->
             String.is_prefix msg ~prefix:"the session is inconsistent after an earlier shape error")));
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
  Verdict.case "per-step parse count across all einsum forms and product-space proxies" (fun () ->
      Tensor.unsafe_reinitialize ();
      let (), parses =
        Shape.For_testing.with_einsum_parse_counter (fun () ->
            let vec n =
              Tensor.term_init
                (Array.init n ~f:(fun i -> Float.of_int (i + 1)))
                ~grad_spec:Require_grad ~output_dims:[ n ] ()
            in
            let mat rows cols =
              Tensor.term_init
                (Array.init (rows * cols) ~f:(fun i -> Float.of_int (i + 1)))
                ~grad_spec:Require_grad ~output_dims:[ rows; cols ] ()
            in
            let a = mat 2 2 and b = mat 2 2 and c = mat 2 2 in
            ignore (NTDSL.einsum1 "ij => ji" a () : Tensor.t);
            ignore (NTDSL.einsum "ij; jk => ik" a b () : Tensor.t);
            ignore (NTDSL.einsum3 "ij; jk; km => im" a b c () : Tensor.t);
            ignore (NTDSL.concat_sum "a; b => a^b" [| vec 2; vec 3 |] () : Tensor.t);
            (* Differentiable [einmax1] and [tropical] force [product_space_shape] after
               registration; both must reuse the spec's single parse and arity classification. *)
            ignore (TDSL.einmax1 "ij => i" a () : Tensor.t);
            ignore (TDSL.tropical "ij; jk => ik" a b () : Tensor.t);
            Shape.finish_inference ())
      in
      p "six einsum steps (including einmax1 and tropical pspace) parse exactly six times"
        (parses = 6));
  Verdict.case "shared einsum_spec across interleaved arities" (fun () ->
      (* Refused reuse: an intervening Permute arity mismatch must not evict or re-parse before
         product_space_shape and closure. *)
      Tensor.unsafe_reinitialize ();
      let (mismatch_msg, untainted), refused_reuse_parses =
        Shape.For_testing.with_einsum_parse_counter (fun () ->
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
            let untainted = Option.is_none (Shape.taint_provenance ()) in
            ignore (Shape.product_space_shape ~shape:res1 ~logic:bin_step.logic : Shape.t);
            Shape.finish_inference ();
            (mismatch_msg, untainted))
      in
      p "reusing a binary-cached einsum_spec in Permute still refuses with exact arity diagnostic"
        (Option.equal String.equal mismatch_msg
           (Some "Invalid permutation spec (expected one argument): a; a => a"));
      p "reused-spec arity mismatch leaves session untainted" untainted;
      p "interleaved refused Permute + binary product_space_shape + closure parses once"
        (refused_reuse_parses = 1);
      (* Successful reuse: an intervening 2-operand Block sharing the same einsum_spec must not
         evict or re-parse before binary product_space_shape and closure. *)
      Tensor.unsafe_reinitialize ();
      let (), block_reuse_parses =
        Shape.For_testing.with_einsum_parse_counter (fun () ->
            let s1 = Shape.make ~output_dims:[ 2 ] ~debug_name:"b_s1" ~id:50 () in
            let s2 = Shape.make ~output_dims:[ 2 ] ~debug_name:"b_s2" ~id:51 () in
            let res1 = Shape.make ~output_dims:[ 2 ] ~debug_name:"b_res1" ~id:52 () in
            let res2 = Shape.make ~output_dims:[ 2 ] ~debug_name:"b_res2" ~id:53 () in
            let shared = Shape.einsum_spec "a; a => a" in
            let bin_step =
              Shape.make_update_step ~shape:res1
                ~logic:(Broadcast (Einsum (shared, []), s1, s2))
                ~neutral_elem:None ~result_prec:None
            in
            Shape.propagate_shapes bin_step;
            let block_step =
              Shape.make_update_step ~shape:res2
                ~logic:(Block { spec = shared; delayed_vars = []; rhses = [ s1; s2 ] })
                ~neutral_elem:None ~result_prec:None
            in
            Shape.propagate_shapes block_step;
            ignore (Shape.product_space_shape ~shape:res1 ~logic:bin_step.logic : Shape.t);
            Shape.finish_inference ())
      in
      p "interleaved Block + binary product_space_shape + closure parses once"
        (block_reuse_parses = 1))
