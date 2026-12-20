(* gh-ocannl-2977. A repeated output coordinate r affects the cotangent, but neither summand nor the
   set of rivals. Derive both routes over the same forward contraction. Positive dimensions, finite
   binary32 scores and no padding. *)

open Base
open Ocannl
open Ocannl.Nn_blocks.DSL_modules
module A = Ir.Assignments
module N = Ir.Tnode

type route = Product | Compact
type t = { loss : Tensor.t; update : A.comp; gate : N.t; dx : N.t; dz : N.t; output : N.t }

let spec = "ik; j => ijr"

let compact x z =
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =:@^ v1 + v2 in
  let grad_asn ~t ~g ~t1 ~t2 ~projections:_ =
    (* The cotangent has the shape of the result. Its [diff] field is still being assembled, so give
       its node that shape explicitly for raw_accum. *)
    let dy = { t with Tensor.value = g; forward = A.empty_comp } in
    let zero = NTDSL.ndarray [| 0. |] ~output_dims:[] () in
    [%cd
      { sums } =: add t1 t2 ~logic:"ik; j => ijk";
      { gate } =: eq t sums ~logic:"ij0; ijk => ijk";
      t1.grad =+ where gate dy zero ~logic:"ijk; ijr; => ik";
      t2.grad =+ where gate dy zero ~logic:"ijk; ijr; => j"]
  in
  Tensor.binop
    ~compose_op:(Shape.Einsum (Shape.einsum_spec spec, []))
    ~op_asn ~grad_asn ~op_label:"gate_compact" x z ()

let grad x = (Option.value_exn ~here:[%here] x.Tensor.diff).grad

let gate_for update lhs dy =
  A.find_map_leaves update.A.asgns ~f:(function
    | Accum_op
        {
          lhs = dst;
          accum = Add;
          rhs = Ternop { op = Where; rhs1 = Node gate; rhs2 = Node g; _ };
          _;
        }
      when N.equal lhs dst && N.equal dy g ->
        Some gate
    | _ -> None)
  |> Option.value_exn ~here:[%here]

let build route ~name ~rows ~cols ~repeats ~taps ~x ~z ~dy =
  let input suffix output_dims values =
    Tensor.term_init ~prec:Ir.Ops.single ~grad_spec:Tensor.Require_grad values
      ~label:[ name ^ suffix ]
      ~batch_dims:[] ~input_dims:[] ~output_dims ()
  in
  let x = input "_x" [ rows; taps ] x and z = input "_z" [ cols ] z in
  let y = match route with Product -> TDSL.tropical spec x z () | Compact -> compact x z in
  let weights =
    NTDSL.ndarray dy ~prec:Ir.Ops.single
      ~label:[ name ^ "_dy" ]
      ~output_dims:[ rows; cols; repeats ] ()
  in
  let%op loss = y +* "ijr; ijr => 0" weights in
  let update = Train.grad_update loss in
  let update = { update with asgns = A.Block_comment (name, update.asgns) } in
  let dx = grad x and dz = grad z in
  let gate = gate_for update dx (grad y) in
  if not (N.equal gate (gate_for update dz (grad y))) then failwith "different gate buffers";
  { loss; update; gate; dx; dz; output = y.Tensor.value }
