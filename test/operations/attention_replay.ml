(* gh-ocannl-2983. Replay the two n=2 certificates on the original fourteen forward steps. Supply
   the marked batch rows before registration. No extra views, gradient steps, parameter
   initialization or numerical computation. See docs/research/a0-coverage.md. *)
open Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Row = Ocannl.Row

type split = Interior | Endpoints | Move_exp | Move_sum | Move_projection

let replay choice =
  Tensor.unsafe_reinitialize ();
  let ids = ref 0 in
  let fresh () =
    Int.incr ids;
    !ids
  in
  let port debug_name spec = Shape.of_spec ~debug_name ~id:(fresh ()) spec in
  let scalar debug_name =
    Shape.make ~debug_name ~id:(fresh ()) ~batch_dims:[] ~input_dims:[]
      ~output_axes:[ (Row.bcast_if_1, 1) ]
      ()
  in
  let steps = ref [] in
  let register shape logic =
    let step = Shape.make_update_step ~shape ~logic ~neutral_elem:None ~result_prec:None in
    Shape.propagate_shapes step;
    steps := step :: !steps;
    shape
  in
  let binary out op a b = register out (Shape.Broadcast (op, a, b)) in
  let unary out op a = register out (Shape.Transpose (op, a)) in
  let reduce name batch a =
    (* Leave just the fixed-index input axis open. Its broadcast basis is checked below. *)
    let out = port name (batch ^ "|u->2") in
    let spec = Ocannl.Nn_blocks.reduce_specified_axes " ... | t -> ..." in
    unary out (Permute (Shape.einsum_spec spec, [])) a
  in
  let large = match choice with Endpoints -> "~,2,5,3,2,3" | _ -> "~,2,5,3" in
  let x = port "x" "2,3|->8" in
  let source = port "source" "2,5,3|->8" in
  let project name = binary (port name "~,2,3|->2,4") Compose (port ("w_" ^ name) "|8->2,4") x in
  let q = project "q" in
  let k = project "k" in
  let v = binary (port "v" (large ^ "|->2,3")) Compose (port "w_v" "|8->2,3") source in
  let einsum s = Shape.Einsum (Shape.einsum_spec s, []) in
  let score name = port name "~,2,3|3->2" in
  let scores = binary (score "scores") (einsum "...s|hd;...t|hd=>...s|t->h") q k in
  let scale = unary (scalar "scale") Pointwise_un (scalar "width") in
  let scaled = binary (score "scaled") Pointwise_bin scores scale in
  let maximum = reduce "maximum" "~,2,3" scaled in
  let centered = binary (score "centered") Pointwise_bin scaled maximum in
  let exp_batch = match choice with Endpoints | Move_exp -> "~,2,3" | _ -> "2,~,3" in
  let exp = unary (port "exp" (exp_batch ^ "|3->2")) Pointwise_un centered in
  let sum_batch = match choice with Endpoints | Move_sum -> "~,2,3" | _ -> "2,~,3" in
  let sum = reduce "sum" sum_batch exp in
  let weights = binary (port "weights" (large ^ "|3->2")) Pointwise_bin exp sum in
  let context =
    binary (port "context" (large ^ "|->2,3")) (einsum "...s|t->h;...t|he=>...s|he") weights v
  in
  let proj_batch = match choice with Endpoints | Move_projection -> large | _ -> "2,~,5,3" in
  let projected =
    binary (port "projected" (proj_batch ^ "|->8")) Compose (port "w_o" "|2,3->8") context
  in
  let residual_batch = match choice with Endpoints -> "~,2,3,2,5,3,2,3" | _ -> "~,2,3,5,3" in
  let result = binary (port "residual" (residual_batch ^ "|->8")) Pointwise_bin x projected in
  ignore (Shape.to_dims result);
  List.iter !steps ~f:(fun step -> ignore (Shape.get_projections step));
  let top (a : Shape.t) =
    match a.input.dims with
    | [ Row.Dim { d = 1; basis; _ } ] -> String.equal basis Row.bcast_if_1
    | _ -> false
  in
  let marker (a : Shape.t) = List.length a.batch.beg_dims in
  (Shape.to_dims weights, top maximum && top sum, List.map [ exp; sum; projected ] ~f:marker)

let () =
  let accepts label choice expected mark =
    let dims, tops, markers = replay choice in
    p label
      (Array.equal Int.equal dims expected
      && tops
      && List.equal Int.equal markers [ mark; mark; mark ])
  in
  accepts "interior markers admit rank three on the original forward graph" Interior
    [| 2; 5; 3; 2; 3 |] 1;
  accepts "endpoint markers admit rank five on the original forward graph" Endpoints
    [| 2; 5; 3; 2; 3; 2; 3 |] 0;
  let refuses name choice other =
    let trace =
      match replay choice with exception Row.Shape_error (_, trace) -> trace | _ -> []
    in
    p_exists
      ("moving only the " ^ name ^ " marker to the front conflicts with extent 2")
      trace
      ~f:(function
        | Row.Dim_mismatch [ Row.Dim x; Row.Dim y ] ->
            (x.d = 2 && y.d = other) || (x.d = other && y.d = 2)
        | _ -> false)
  in
  refuses "exponential" Move_exp 5;
  refuses "sum" Move_sum 5;
  refuses "projection" Move_projection 3
