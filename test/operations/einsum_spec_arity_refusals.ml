(* gh-ocannl-2989 (SHP-7): pin the single-parse and arity-check boundary for einsum specs.
   Construction of [Shape.einsum_spec] and [Shape.make_update_step] is lazy and neither raises nor
   taints; [Shape.propagate_shapes] forces the parse and arity check before any session write;
   [Shape.product_space_shape] preserves its refusal diagnostics. The compile control in
   [shape_private_compile_control] covers unregistered steps. A reset or rewind must invalidate
   projections published by an unfinished closure (gh-ocannl-3042, gh-ocannl-3079). *)

open Base
open Ocannl
open Nn_blocks.DSL_modules
open Verdict.Claims

let leaf () = NTDSL.term ~fetch_op:(Constant 2.) ()
let shape_error f = match f () with () -> None | exception Row.Shape_error (msg, _) -> Some msg

let projections_refusal step =
  shape_error (fun () -> ignore (Shape.get_projections step : Ir.Indexing.projections))

let propagate step = ignore (Shape.propagate_shapes step : Shape.registered_step)

let lost_registration (registered : Shape.registered_step) =
  let step = (registered :> Shape.update_step) in
  let expected =
    Printf.sprintf
      "get_projections: the update step of #%d %s is no longer registered in the current inference \
       session; re-run its definition"
      step.shape.id step.shape.debug_name
  in
  Option.equal String.equal (projections_refusal registered) (Some expected)

let partial_publication ~label ~checkpoint =
  Tensor.unsafe_reinitialize ();
  let vec name id n =
    Shape.make ~batch_dims:[] ~input_dims:[] ~output_dims:[ n ] ~debug_name:name ~id ()
  in
  let x = vec "x" 60 6 and k = vec "k" 61 3 in
  let make shape logic neutral_elem =
    Shape.make_update_step ~shape ~logic ~neutral_elem ~result_prec:None
  in
  (* Close both shapes before the checkpoint so the copy can be registered again after rewind. Only
     its registration belongs to the failing closure. *)
  let result = vec "copy" 62 3 in
  let copy () = make result (Transpose (Pointwise_un, k)) None in
  let committed = Shape.propagate_shapes (copy ()) in
  let step = copy () in
  let before = Shape.get_projections committed in
  (* Newest first: the product window claims x's margins, the copy publishes, then the sum window
     needs a different neutral and aborts the closure. *)
  let window id neutral =
    make
      (Shape.make ~debug_name:"window" ~id ())
      (Broadcast (Einsum (Shape.einsum_spec "o=+k; k => o", []), x, k))
      (Some neutral)
    |> Shape.propagate_shapes
  in
  let pending = window 63 0. in
  let ck = checkpoint () in
  let published = Shape.propagate_shapes step in
  ignore (window 64 1. : Shape.registered_step);
  p
    (label ^ "closure fails on the older window's padding neutral")
    (Option.exists
       (shape_error Shape.finish_inference)
       ~f:(String.is_prefix ~prefix:"Conflicting padding neutral elements"));
  p
    (label ^ "the failed closure published the copy's projections")
    (Option.is_some (published :> Shape.update_step).unsafe_projections);
  (ck, committed, before, pending, published)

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
        match propagate step with () -> None | exception Utils.User_error msg -> Some msg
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
        match propagate step_with_source with
        | () -> None
        | exception Utils.User_error msg -> Some msg
      in
      p "malformed spec with source quotes source and evaluated exec"
        (Option.exists source_err ~f:(fun msg ->
             String.is_prefix msg
               ~prefix:
                 "Shape.einsum_of_spec: while parsing: src_spec (evaluated as: a; b => => a) error:")));
  Verdict.case "registered step in a tainted session" (fun () ->
      Tensor.unsafe_reinitialize ();
      let vec name id d = Shape.make ~output_dims:[ d ] ~debug_name:name ~id () in
      let s2 = vec "s2" 20 2 and s3 = vec "s3" 21 3 in
      let step id rhs =
        Shape.make_update_step ~shape:(vec "res" id 2)
          ~logic:(Broadcast (Einsum (Shape.einsum_spec "a; a => a", []), s2, rhs))
          ~neutral_elem:None ~result_prec:None
      in
      let registered = Shape.propagate_shapes (step 22 s2) in
      let failure = shape_error (fun () -> propagate (step 23 s3)) in
      p "a conflicting propagation taints the session"
        (Option.is_some failure && Option.is_some (Shape.taint_provenance ()));
      p "a pending registered step is then refused with the taint"
        (Option.exists (projections_refusal registered) ~f:(fun msg ->
             String.is_prefix msg ~prefix:"the session is inconsistent after an earlier shape error")));
  Verdict.case "registration undone before projection publication" (fun () ->
      Tensor.unsafe_reinitialize ();
      let x = leaf () in
      (* Keep the shape on the checkpoint's frontier, but register this step only afterwards. *)
      let step =
        Shape.make_update_step ~shape:x.shape
          ~logic:(Terminal { is_param = false; logic = Fetch (Constant 0.) })
          ~neutral_elem:None ~result_prec:None
      in
      let ck = Tensor.checkpoint ~label:"before registration" () in
      let registered = Shape.propagate_shapes step in
      Tensor.rewind ck;
      let before = Tensor.checkpoint ~label:"before read" () in
      p "rewinding registration before publication reports the lost registration"
        (lost_registration registered);
      p "the refused read leaves the frontier shape open" (not x.shape.closed);
      p_empty "the refused read leaves the rewound session unchanged"
        ~over:Tensor.For_testing.restore_categories
        (Tensor.For_testing.checkpoint_differences before));
  List.iter [ `Explicit; `Last_closure; `Omit_steps ] ~f:(fun mode ->
      let label =
        match mode with
        | `Explicit -> "explicit rewind"
        | `Last_closure -> "rewind to last closure"
        | `Omit_steps -> "omitting step restoration"
      in
      Verdict.case label (fun () ->
          let checkpoint () = Tensor.checkpoint ~label () in
          let ck, committed, before, _, published =
            partial_publication ~label:(label ^ " - ") ~checkpoint
          in
          let step = (published :> Shape.update_step) in
          let stale = Option.value_exn step.unsafe_projections in
          (match mode with
          | `Explicit -> Tensor.rewind ck
          | `Last_closure -> Tensor.rewind_to_last_closure ()
          | `Omit_steps -> Tensor.For_testing.rewind_omitting ~omit:"steps" ck);
          match mode with
          | `Omit_steps ->
              p "omitting step restoration exposes the failed closure's projections"
                (phys_equal stale (Shape.get_projections published))
          | `Explicit | `Last_closure ->
              p
                (label ^ " reports the lost registration after publication")
                (lost_registration published);
              p
                (label ^ " preserves committed projections")
                (phys_equal before (Shape.get_projections committed));
              p
                (label ^ " permits re-registration with fresh projections")
                (try
                   let fresh = Shape.get_projections (Shape.propagate_shapes step) in
                   not (phys_equal stale fresh)
                 with Row.Shape_error _ -> false)));
  Verdict.case "reset after partial projection publication" (fun () ->
      let (), committed, before, pending, published =
        partial_publication ~label:"" ~checkpoint:Fn.id
      in
      Tensor.unsafe_reinitialize ();
      p "reset clears the partial publication on the step"
        (Option.is_none (published :> Shape.update_step).unsafe_projections);
      let discarded step =
        Option.exists (projections_refusal step)
          ~f:(String.is_substring ~substring:"discarded by the session reset")
      in
      p "reset discards projections published by the failed closure" (discarded published);
      p "reset discards the pending step too" (discarded pending);
      let reset = Tensor.checkpoint ~label:"after reset" () in
      let reuse (step : Shape.registered_step) =
        shape_error (fun () -> propagate (step :> Shape.update_step))
      in
      p "registration refuses a discarded step"
        (Option.exists (reuse published)
           ~f:(String.is_substring ~substring:"discarded by the session reset"));
      p "registration refuses a committed step"
        (Option.exists (reuse committed)
           ~f:(String.is_substring ~substring:"already has projections"));
      p_empty "neither refusal changes the new session" ~over:Tensor.For_testing.restore_categories
        (Tensor.For_testing.checkpoint_differences reset);
      Tensor.unsafe_reinitialize ();
      p "reset preserves committed projections"
        (phys_equal before (Shape.get_projections committed)));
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
            propagate bin_step;
            let unary_step =
              Shape.make_update_step ~shape:res2
                ~logic:(Transpose (Permute (shared, []), s1))
                ~neutral_elem:None ~result_prec:None
            in
            let mismatch_msg =
              match propagate unary_step with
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
            propagate bin_step;
            let block_step =
              Shape.make_update_step ~shape:res2
                ~logic:(Block { spec = shared; delayed_vars = []; rhses = [ s1; s2 ] })
                ~neutral_elem:None ~result_prec:None
            in
            propagate block_step;
            ignore (Shape.product_space_shape ~shape:res1 ~logic:bin_step.logic : Shape.t);
            Shape.finish_inference ())
      in
      p "interleaved Block + binary product_space_shape + closure parses once"
        (block_reuse_parses = 1))
