(* gh-ocannl-773: [Indexing.reflect_projection] turns an access's per-axis indices into the single
   affine index of the flat, row-major offset that access reads. It carried a [Concat] arm that gave
   every segment symbol of a concatenated axis the SAME stride, under a [FIXME] saying concatenation
   was not handled -- which it was not: a concatenation's segments partition the axis into disjoint
   sub-ranges, so its contribution is not one stride times one symbol and has no single-term affine
   form. The arm is now an explicit refusal.

   A refusal is only half of what the change needs pinned. The other half is that the arms that DO
   run still compute the offset formula the function is named for, so each leg below evaluates the
   returned affine index at concrete symbol values and compares it against row-major arithmetic
   computed independently -- over every point of the index space, not one sample. The last leg is
   executed rather than symbolic: [reflect_projection]'s sole caller is the [Range_over_offsets]
   fetch, so a materialized offsets tensor is the function's answer at every cell, run through the
   backend. *)

open Base
open Ocannl.Operation.DSL_modules
module Idx = Ir.Indexing
open Verdict.Claims

(* The value of an affine axis index under an assignment of the symbols. Deliberately partial: a
   [Sub_axis] or [Concat] never appears in what [reflect_projection] RETURNS (it always returns one
   [Affine]), so reaching those arms would be a bug in this test. *)
let eval (env : Idx.symbol -> int) (idx : Idx.axis_index) : int =
  match idx with
  | Idx.Fixed_idx i -> i
  | Idx.Iterator s -> env s
  | Idx.Affine { symbols; offset } ->
      List.fold symbols ~init:offset ~f:(fun acc (c, s) -> acc + (c * env s))
  | Idx.Sub_axis | Idx.Concat _ -> failwith "reflect_projection returned a non-affine index"

let env_of alist s =
  match List.Assoc.find alist s ~equal:Idx.equal_symbol with
  | Some v -> v
  | None -> failwith "unbound symbol in the reflected offset"

(* Every point of a rectangular index space, in row-major order. *)
let points dims =
  Array.fold_right dims ~init:[ [] ] ~f:(fun d acc ->
      List.concat_map (List.init d ~f:Fn.id) ~f:(fun i -> List.map acc ~f:(fun rest -> i :: rest)))

let () =
  (* --- All-iterator projection: the offset must be plain row-major arithmetic. The dims are
     pairwise distinct and none is 1, so a dropped axis, a swapped stride or a stride computed from
     the wrong neighbour all change some point's answer. --- *)
  let dims = [| 2; 3; 4 |] in
  let i = Idx.get_symbol () and j = Idx.get_symbol () and k = Idx.get_symbol () in
  let reflected =
    Idx.reflect_projection ~dims ~projection:[| Idx.Iterator i; Idx.Iterator j; Idx.Iterator k |]
  in
  p_all "the all-iterator offset is row-major at every point" (points dims) ~f:(function
    | [ a; b; c ] -> eval (env_of [ (i, a); (j, b); (k, c) ]) reflected = (((a * 3) + b) * 4) + c
    | _ -> false);

  (* --- Mixed projection: a [Fixed_idx] contributes its own stride-scaled constant, an [Affine]
     scales both its coefficient and its offset by the axis stride, and a [Sub_axis] (an axis folded
     into its neighbour) contributes nothing. Each of the four constructors reaches a different fold
     arm here, and each carries a value no other arm would produce. --- *)
  let dims = [| 2; 3; 4; 5 |] in
  let a_sym = Idx.get_symbol () and b_sym = Idx.get_symbol () in
  let reflected =
    Idx.reflect_projection ~dims
      ~projection:
        [|
          Idx.Iterator a_sym;
          Idx.Fixed_idx 2;
          Idx.Sub_axis;
          Idx.affine ~symbols:[ (2, b_sym) ] ~offset:1;
        |]
  in
  p_all "the mixed-constructor offset agrees with row-major arithmetic"
    (points [| 2; 2 |])
    ~f:(function
      | [ a; b ] ->
          (* Strides for [| 2; 3; 4; 5 |] are 60, 20, 5, 1. [Sub_axis] contributes 0. *)
          eval (env_of [ (a_sym, a); (b_sym, b) ]) reflected
          = (a * 60) + (2 * 20) + 0 + ((2 * b) + 1)
      | _ -> false);

  (* --- The refusal. A concatenated axis reaches no caller (its segments are iterated one loop
     each, and [Concat] indices are eliminated during lowering), so this is the impossibility stated
     rather than approximated. --- *)
  let refused =
    try
      ignore
        (Idx.reflect_projection ~dims:[| 2; 4 |]
           ~projection:[| Idx.Iterator i; Idx.Concat [ j; k ] |]
          : Idx.axis_index);
      false
    with Utils.User_error msg -> String.is_substring msg ~substring:"concatenated axis"
  in
  p "a concatenated axis is refused rather than mis-strided" refused;

  (* --- Executed: the sole caller. A [Range_over_offsets] tensor fills every cell with
     [reflect_projection] of that cell's indices, so a materialized one must read 0, 1, 2, ... in
     row-major order across batch, output and input axes alike. --- *)
  let ctx = Context.auto () in
  let offsets =
    TDSL.range_of_shape ~label:[ "off" ] ~batch_dims:[ 2 ] ~output_dims:[ 3 ] ~input_dims:[ 4 ] ()
  in
  let ctx = Ocannl.Train.forward_once ctx offsets in
  let values = Context.get_values ctx offsets.Tensor.value in
  p "the offsets tensor is fully materialized" (Array.length values = 24);
  p_all "every offsets cell holds its own flat position"
    (List.init (Array.length values) ~f:Fn.id)
    ~f:(fun n -> Float.equal values.(n) (Float.of_int n));

  (* --- Overflow refusals: stride products, scaled fixed/affine offsets, scaled affine
     coefficients, offset sums, and cross-axis coalescing must refuse with [Invalid_argument] rather
     than wrap silently, while boundary-fitting inputs still succeed. --- *)
  let raises_invalid_arg_naming ~substr f =
    match f () with
    | _ -> false
    | exception Invalid_argument msg -> String.is_substring msg ~substring:substr
  in
  let s = Idx.get_symbol () in
  let s_ident = Idx.symbol_ident s in
  let d61 = 1 lsl 61 and d31 = 1 lsl 31 in
  p "stride product overflow on inner axis refuses"
    (raises_invalid_arg_naming ~substr:"stride product" (fun () ->
         Idx.reflect_projection ~dims:[| 2; d31; d31 |]
           ~projection:[| Idx.Sub_axis; Idx.Sub_axis; Idx.Fixed_idx 0 |]));
  p "stride product overflow on outermost axis refuses"
    (raises_invalid_arg_naming ~substr:"stride product" (fun () ->
         Idx.reflect_projection ~dims:[| 2; d61 |] ~projection:[| Idx.Iterator i; Idx.Iterator j |]));
  p "control: [| max_int; 1 |] fits and keeps stride 1"
    (Idx.equal_axis_index
       (Idx.reflect_projection ~dims:[| Int.max_value; 1 |]
          ~projection:[| Idx.Iterator i; Idx.Fixed_idx 0 |])
       (Idx.Iterator i));
  p "control: [| 2^31 - 1; 2^31 |] fits and keeps exact strides"
    (Idx.equal_axis_index
       (Idx.reflect_projection
          ~dims:[| d31 - 1; d31 |]
          ~projection:[| Idx.Iterator i; Idx.Iterator j |])
       (Idx.affine ~symbols:[ (d31, i); (1, j) ] ~offset:0));
  p "fixed offset product overflow refuses"
    (raises_invalid_arg_naming ~substr:"fixed offset product" (fun () ->
         Idx.reflect_projection ~dims:[| 1; d61 |]
           ~projection:[| Idx.Fixed_idx 2; Idx.Fixed_idx 0 |]));
  p "fixed offset sum overflow refuses"
    (raises_invalid_arg_naming ~substr:"offset sum" (fun () ->
         Idx.reflect_projection ~dims:[| 1; d61 |]
           ~projection:[| Idx.Fixed_idx 1; Idx.Fixed_idx d61 |]));
  p "control: fixed offset reaching max_int succeeds"
    (Idx.equal_axis_index
       (Idx.reflect_projection ~dims:[| 1; d61 |]
          ~projection:[| Idx.Fixed_idx 1; Idx.Fixed_idx (d61 - 1) |])
       (Idx.Fixed_idx Int.max_value));
  p "affine coefficient product overflow refuses"
    (raises_invalid_arg_naming ~substr:"affine coefficient product" (fun () ->
         Idx.reflect_projection ~dims:[| 1; d61 |]
           ~projection:[| Idx.affine ~symbols:[ (2, s) ] ~offset:0; Idx.Fixed_idx 0 |]));
  p "affine offset product overflow refuses"
    (raises_invalid_arg_naming ~substr:"affine offset product" (fun () ->
         Idx.reflect_projection ~dims:[| 1; d61 |]
           ~projection:[| Idx.affine ~symbols:[ (1, s) ] ~offset:2; Idx.Fixed_idx 0 |]));
  p "affine offset sum overflow refuses"
    (raises_invalid_arg_naming ~substr:"offset sum" (fun () ->
         Idx.reflect_projection ~dims:[| 1; d61 |]
           ~projection:[| Idx.affine ~symbols:[ (1, s) ] ~offset:1; Idx.Fixed_idx d61 |]));
  p "cross-axis coalescing overflow refuses naming symbol"
    (raises_invalid_arg_naming ~substr:s_ident (fun () ->
         Idx.reflect_projection ~dims:[| 1; d61 |]
           ~projection:[| Idx.Iterator s; Idx.affine ~symbols:[ (d61, s) ] ~offset:0 |]));
  p "control: affine projection reaching max_int offset succeeds"
    (Idx.equal_axis_index
       (Idx.reflect_projection ~dims:[| 1; d61 |]
          ~projection:[| Idx.affine ~symbols:[ (1, s) ] ~offset:1; Idx.Fixed_idx (d61 - 1) |])
       (Idx.affine ~symbols:[ (d61, s) ] ~offset:Int.max_value))
