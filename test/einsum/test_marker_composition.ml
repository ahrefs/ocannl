(* gh-ocannl-2976. Identity permutations agree on every element, but can disagree on where a later
   composition inserts its extra axes. The probes use real %op syntax. *)
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Row = Ocannl.Row

let left x =
  let%op y = x ++ "..r..,i,j => ..r..,i,j" in
  y

let middle x =
  let%op y = x ++ "i,..r..,j => i,..r..,j" in
  y

let right x =
  let%op y = x ++ "i,j,..r.. => i,j,..r.." in
  y

let whole x =
  let%op y = x ++ "..r.. => ..r.." in
  y

let plain x =
  let%op y = x ++ "ij => ij" in
  y

let read label z =
  let forward t =
    let comp = Ocannl.Train.forward t in
    { comp with asgns = Ir.Assignments.Block_comment ("marker_" ^ label, comp.asgns) }
  in
  let ctx = Ocannl.Train.run_once ~f:forward (Context.auto ()) z in
  Fun.protect
    ~finally:(fun () -> Context.release ctx)
    (fun () -> Context.get_values ctx z.Tensor.value)

(* For row-major ranges W, X the answer at output o is the dot product of the o-th block of W
   offsets with the X offsets selected by the surface expression. All products and sums here are
   integers below 2^24. *)
let reference input_dims index =
  let n = List.fold_left ( * ) 1 input_dims in
  Array.init 2 (fun o ->
      let sum = ref 0 in
      for k = 0 to n - 1 do
        sum := !sum + (((o * n) + k) * index k)
      done;
      float_of_int !sum)

let probe ?(axes = [ (Row.default_basis, 3); (Row.default_basis, 5) ]) label permute input_dims
    expected =
  Tensor.unsafe_reinitialize ();
  let x = TDSL.range_of_shape ~output_axes:axes () in
  let w = TDSL.range_of_shape ~input_dims ~output_dims:[ 2 ] () in
  let y = permute x in
  let compose () =
    let%op z = w * y in
    ignore (Shape.to_dims z.Tensor.shape);
    z
  in
  match expected with
  | None ->
      p
        (label ^ " rejects misaligned dimensions")
        (match compose () with
        | exception Row.Shape_error ("dimension comparison for axis: mismatch", _) -> true
        | _ -> false)
  | Some (split, index) ->
      let z = compose () in
      pf "%s places its marker at %d" label split
        (List.length y.Tensor.shape.output.beg_dims = split);
      p_all2
        (label ^ " reads the intended coordinates")
        (read label z) (reference input_dims index) ~f:Float.equal

let () =
  let same = [ 3; 5 ] and before = [ 9; 3; 5 ] and between = [ 3; 9; 5 ] and after = [ 3; 5; 9 ] in
  let trailing k = k mod 15 in
  let sandwich k = (k / 45 * 5) + (k mod 5) in
  probe "left on 3x5" left same (Some (0, Fun.id));
  probe "middle on 3x5" middle same (Some (1, Fun.id));
  probe "right on 3x5" right same (Some (2, Fun.id));
  probe "left on 9x3x5" left before (Some (0, trailing));
  probe "middle on 9x3x5" middle before None;
  probe "literal on 3x9x5" Fun.id between None;
  probe "whole row on 3x9x5" whole between None;
  probe "no ellipsis on 3x9x5" plain between None;
  probe "left on 3x9x5" left between None;
  probe "middle on 3x9x5" middle between (Some (1, sandwich));
  probe "whole row inherits middle on 3x9x5"
    (fun x -> whole (middle x))
    between
    (Some (1, sandwich));
  probe "right on 3x9x5" right between None;
  probe "right on 3x5x9" right after (Some (2, fun k -> k / 9));
  (* Coincident sizes allow either choice to run, even if projection and shape disagree. *)
  probe "left on 3x3x5" left [ 3; 3; 5 ] (Some (0, trailing));
  probe "middle on 3x3x5" middle [ 3; 3; 5 ] (Some (1, fun k -> (k / 15 * 5) + (k mod 5)))

let () =
  Tensor.unsafe_reinitialize ();
  let x = TDSL.range_of_shape ~output_dims:[ 3; 5 ] () in
  let y = middle x in
  let w = TDSL.range_of_shape ~output_dims:[ 3; 9; 5 ] () in
  let%op z = w + y in
  p_all2 "pointwise output keeps the free middle iterator" (read "pointwise" z)
    (Array.init 135 (fun k -> float_of_int (k + (k / 45 * 5) + (k mod 5))))
    ~f:Float.equal

let () =
  let before x =
    let%op y = x ++ "i,..r..,m,j => i,..r..,m,j" in
    y
  in
  let after x =
    let%op y = x ++ "i,m,..r..,j => i,m,..r..,j" in
    y
  in
  let axes basis = [ (Row.default_basis, 3); (basis, 1); (Row.default_basis, 5) ] in
  let top = axes Row.bcast_if_1 and exact = axes Row.default_basis in
  let outside k = (k / 315 * 5) + (k mod 5) in
  probe ~axes:top "before broadcast 1 on 3x7x9x5" before [ 3; 7; 9; 5 ] (Some (1, outside));
  probe ~axes:top "after broadcast 1 on 3x7x9x5" after [ 3; 7; 9; 5 ] (Some (2, outside));
  probe ~axes:exact "before default 1 on 3x1x9x5" before [ 3; 1; 9; 5 ] None;
  probe ~axes:exact "after default 1 on 3x1x9x5" after [ 3; 1; 9; 5 ]
    (Some (2, fun k -> (k / 45 * 5) + (k mod 5)))

(* A closed operand is shared between two reductions. It keeps its marker, but the loops inserted at
   that marker belong to the consumer. A third use changes the marker explicitly. Concatenation only
   collects the three results for one readback. *)
let shared ~reverse =
  Tensor.unsafe_reinitialize ();
  let x = TDSL.range_of_shape ~output_dims:[ 3; 5 ] () in
  let y = whole (middle x) in
  let contract input_dims operand =
    let w = TDSL.range_of_shape ~input_dims ~output_dims:[ 2 ] () in
    let%op z = w * operand in
    z
  in
  let one () = contract [ 3; 3; 5 ] y and two () = contract [ 3; 2; 3; 5 ] y in
  let a, b =
    if reverse then
      let b = two () in
      (one (), b)
    else
      let a = one () in
      (a, two ())
  in
  let c = contract [ 3; 3; 5 ] (left y) in
  let%op result = concat "a; b; c => a^b^c" [| a; b; c |] in
  let expected =
    Array.concat
      [
        reference [ 3; 3; 5 ] (fun k -> (k / 15 * 5) + (k mod 5));
        reference [ 3; 2; 3; 5 ] (fun k -> (k / 30 * 5) + (k mod 5));
        reference [ 3; 3; 5 ] (fun k -> k mod 15);
      ]
  in
  let label = if reverse then "shared_reverse" else "shared_forward" in
  p_all2
    (label ^ " reconstructs each reduction independently")
    (read label result) expected ~f:Float.equal

let () =
  shared ~reverse:false;
  shared ~reverse:true;
  Tensor.unsafe_reinitialize ();
  let x = TDSL.range_of_shape ~output_dims:[ 3; 5 ] () in
  let y = whole (middle x) in
  let w = TDSL.range_of_shape ~input_dims:[ 3; 9; 5 ] ~output_dims:[ 2 ] () in
  let%op first = w * y in
  ignore (Shape.to_dims first.Tensor.shape);
  let v = TDSL.range_of_shape ~input_dims:[ 9; 3; 5 ] ~output_dims:[ 2 ] () in
  let second () =
    let%op other = v * y in
    Shape.to_dims other.Tensor.shape
  in
  p "a second consumer cannot choose another split of the shared binding"
    (match second () with
    | exception Row.Shape_error ("dimension comparison for axis: mismatch", _) -> true
    | _ -> false)

(* Shape.Stripe.one_probe. At consumer coordinate 0011 the three possible reads are 11, 01 and 00.
   Put the only nonzero operand value at the middle split's predicted read. *)
let () =
  let spike n k = Array.init n (fun i -> if i = k then 1. else 0.) in
  let run label permute expected =
    Tensor.unsafe_reinitialize ();
    let x = NTDSL.ndarray (spike 4 1) ~output_dims:[ 2; 2 ] () in
    let w = NTDSL.ndarray (spike 16 3) ~input_dims:[ 2; 2; 2; 2 ] ~output_dims:[] () in
    let y = permute x in
    let%op z = w * y in
    p_all2 (label ^ " gives the predicted scalar") (read label z) [| expected |] ~f:Float.equal
  in
  run "stripe_left" left 0.;
  run "stripe_middle" middle 1.;
  run "stripe_right" right 0.
